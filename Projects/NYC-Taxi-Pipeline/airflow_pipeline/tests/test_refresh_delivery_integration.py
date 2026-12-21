"""Certified delivery integration through the official serialized SSH path.

Synthetic reconciliation and file bytes; real framing, certification, reservation,
activation and state CAS. Only the SSH subprocess is replaced with loopback.
No network, Spark, Parquet decoding or cloud resources.
"""
import hashlib
import json
import multiprocessing
import subprocess
from dataclasses import replace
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
from scripts import refresh_ssh_transport as transport
from scripts import refresh_remote_publisher as publisher
from scripts.refresh_delivery_reservation import read_reservation
from scripts.refresh_delivery_verifier import observe_cache
from scripts.refresh_commit import VerifiedDeliveryEvidence
from scripts.refresh_recovery import RecoveryAction as Action, decide_recovery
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


class CertifiedDeliveryIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.evidence_dir = self.root / "evidence"
        self.store = RefreshStateStore(self.root / "refresh")
        self.store.initialize()
        known = self.root / "known_hosts"
        key = self.root / "id_test"
        known.touch()
        key.touch()
        self.client = transport.SSHTransport(
            host="cache.example.test", user="operator",
            known_hosts=known, identity_file=key,
            remote_project="/srv/nyc", remote_python="/srv/venv/bin/python",
            cache_root="/srv/cache", max_bytes=1024 * 1024,
        )
        network = patch.object(
            transport.subprocess, "run", side_effect=self.loopback
        )
        self.network = network.start()
        self.addCleanup(network.stop)

    def loopback(self, command, *, stdin, stdout, timeout, check):
        from scripts.serving_snapshot_integrity import json_bytes

        result = transport.receive(
            stdin, self.cache, max_bytes=self.client.max_bytes
        )
        stdout.write(json_bytes(result))
        return subprocess.CompletedProcess(command, 0)

    def historical(self):
        historical = {
            "gold_release_id": "airflow-historical",
            "gold_delta_versions": {name: 0 for name in TABLES},
            "logical_window": {"start": "2023-01-01", "end_exclusive": "2023-04-01",
                               "anchor": "PICKUP_DATETIME"},
        }
        args = certificate(self.root, historical)
        pointer = activation.activate_certified_release(
            self.cache, **args, expected_active=None
        )
        return DeliveryIdentity.from_active_pointer(pointer)

    def prepare(self, **reserve_kwargs):
        state = reserve(self.store, **reserve_kwargs)
        lineage = publish_receipt(state.pending, self.root, self.evidence_dir)
        # A temporary Redshift deployment starts empty, regardless of VPS history.
        inputs = certificate(self.root, lineage, audit_id="c" * 32)
        return state, inputs

    def deliver(self, state, inputs):
        return self.client.deliver(
            self.store, candidate_id=state.pending.candidate_id,
            evidence_directory=self.evidence_dir, **inputs,
        )

    def ack_only(self, state):
        return self.client.deliver(
            self.store, candidate_id=state.committed.candidate_id,
            source_dir=None, manifest_bytes=None, publication=None,
            reconciliation=None, evidence_directory=None,
        )

    def recovery(self):
        return decide_recovery(self.store.load(), observe_cache(self.cache))

    def test_first_refresh_from_historical_cache(self):
        old = self.historical()
        self.assertEqual(self.recovery(), Action.STOP)
        adopted = self.client.bind_initial(self.store, old)
        self.assertIsNone(adopted.committed_sources)
        self.assertEqual(self.recovery(), Action.IDLE)
        state, inputs = self.prepare()
        actual_publish = publisher.publish_remote_bound

        def inspect(*args, **kwargs):
            bound = self.store.load()
            self.assertIsNotNone(bound.pending.expected_delivery)
            self.assertEqual(kwargs["predecessor"], old)
            self.assertIsNone(inputs["publication"]["previous_active"])
            self.assertEqual(self.recovery(), Action.RETRY_DELIVERY)
            result = actual_publish(*args, **kwargs)
            self.assertEqual(self.recovery(), Action.STOP)  # pointer alone
            self.assertIsNotNone(read_reservation(self.cache))
            return result

        with patch.object(publisher, "publish_remote_bound", side_effect=inspect):
            committed = self.deliver(state, inputs)
        self.assertEqual(committed.revision, state.revision + 2)
        self.assertIsNone(committed.initial_predecessor)
        self.assertIsNone(committed.pending)
        self.assertIsNone(read_reservation(self.cache))
        self.assertEqual(committed.committed.delivery, observe_cache(self.cache).identity)
        self.assertEqual(self.recovery(), Action.RECONCILE_COMPLETION)

    def test_next_revision_preserves_committed_until_new_commit(self):
        state, inputs = self.prepare()
        old = self.deliver(state, inputs)
        release_completed_refresh(
            self.store, old.committed.candidate_id,
            acknowledge=self.client.acknowledge,
            verify_cleanup=lambda c: c.candidate_id,  # synthetic: no resources
        )
        state, inputs = self.prepare(value=candidate(digest="b" * 64), run_id="manual__second")
        self.assertEqual(state.committed, old.committed)
        actual_publish = publisher.publish_remote_bound

        def inspect(*args, **kwargs):
            self.assertEqual(self.store.load().committed, old.committed)
            self.assertEqual(kwargs["predecessor"], old.committed.delivery)
            result = actual_publish(*args, **kwargs)
            self.assertEqual(self.store.load().committed, old.committed)
            return result

        with patch.object(publisher, "publish_remote_bound", side_effect=inspect):
            updated = self.deliver(state, inputs)
        self.assertNotEqual(updated.committed.candidate_id, old.committed.candidate_id)
        self.assertIsNone(read_reservation(self.cache))

    def test_wrong_historical_approval(self):
        old = self.historical()
        with self.assertRaises(RefreshStateError):
            self.client.bind_initial(self.store, replace(old, activation_id="f" * 64))
        self.assertEqual(self.store.load().revision, 0)

    def fail_commit(self, state, inputs, *, fsync=False):
        original = self.store.commit_verified_delivery

        def interrupted(*args, **kwargs):
            if fsync:
                failure = patch("scripts.refresh_state_store._fsync_directory",
                                side_effect=[None, OSError("injected fsync")])
            else:
                failure = patch("scripts.refresh_state_store.os.replace",
                                side_effect=OSError("injected replace"))
            with failure:
                return original(*args, **kwargs)

        with patch.object(self.store, "commit_verified_delivery", side_effect=interrupted):
            with self.assertRaises(RefreshStateDurabilityError if fsync else OSError):
                self.deliver(state, inputs)

    def test_interrupted_activation_and_recovery(self):
        state, inputs = self.prepare()
        self.fail_commit(state, inputs)
        bound = self.store.load()
        self.assertEqual(bound.revision, state.revision + 1)
        self.assertIsNone(bound.committed)
        self.assertIsNotNone(read_reservation(self.cache))
        self.assertEqual(self.recovery(), Action.STOP)
        committed = self.deliver(state, inputs)
        self.assertEqual(committed.revision, bound.revision + 1)
        self.assertIsNone(read_reservation(self.cache))

    def test_directory_fsync_uncertain_then_recover(self):
        state, inputs = self.prepare()
        self.fail_commit(state, inputs, fsync=True)
        committed = self.store.load()
        self.assertEqual(committed.revision, state.revision + 2)
        self.assertIsNotNone(read_reservation(self.cache))
        with patch.object(publisher, "publish_remote_bound", side_effect=AssertionError("republish")):
            self.assertEqual(self.ack_only(committed), committed)
        self.assertIsNone(read_reservation(self.cache))
        self.assertEqual(self.recovery(), Action.RECONCILE_COMPLETION)

    def test_tampered_active_file_stops(self):
        state, inputs = self.prepare()
        self.fail_commit(state, inputs)
        bound = self.store.load()
        pointer = bound.pending.expected_delivery
        path = self.cache / "releases" / pointer.gold_release_id / TABLES[0] / "part-00000-test.parquet"
        path.write_bytes(b"tampered")
        self.assertEqual(self.recovery(), Action.STOP)
        with self.assertRaises(RefreshStateError):
            self.deliver(state, inputs)
        self.assertEqual(self.store.load(), bound)
        self.assertIsNotNone(read_reservation(self.cache))

    def test_staged_cert_wrong_versions_rejected_before_binding(self):
        state = reserve(self.store)
        lineage = publish_receipt(state.pending, self.root, self.evidence_dir)
        bad = {**lineage, "gold_delta_versions": {name: 999 for name in TABLES}}
        inputs = certificate(self.root, bad)
        with self.assertRaises(RefreshStateError):
            self.deliver(state, inputs)
        self.assertEqual(self.store.load(), state)
        self.network.assert_not_called()
        self.assertIsNone(read_reservation(self.cache))

    def test_publication_lock_excludes_delivery(self):
        state, inputs = self.prepare()
        lock = cache_store._publish_lock
        with lock(self.cache):
            # Probe real contention without blocking this same test process.
            with patch.object(cache_store, "_publish_lock",
                              side_effect=lambda root: lock(root, blocking=False)):
                with self.assertRaises(RefreshStateError) as failure:
                    self.deliver(state, inputs)
                self.assertIsInstance(failure.exception.__cause__, BlockingIOError)
        self.assertIsNone(self.store.load().committed)
        self.assertIsNone(read_reservation(self.cache))
        self.deliver(state, inputs)

    def test_commit_cas_two_processes(self):
        state, inputs = self.prepare()
        self.fail_commit(state, inputs)
        state = self.store.load()
        pending = state.pending
        actual = observe_cache(self.cache).identity
        self.assertEqual(actual, pending.expected_delivery)
        e = VerifiedDeliveryEvidence(pending.candidate_id, pending.raw_references,
                                     pending.execution, actual)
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
        committed = self.store.load()
        self.assertIsNone(committed.pending)
        self.assertEqual(self.ack_only(committed), committed)
        self.assertIsNone(read_reservation(self.cache))

    def test_lost_ack_response_replays_exact_commit_not_publish(self):
        state, inputs = self.prepare()
        ack = publisher.acknowledge_remote

        def lost(*args, **kwargs):
            ack(*args, **kwargs)
            raise OSError("ack response lost")

        with patch.object(publisher, "acknowledge_remote", side_effect=lost):
            with self.assertRaises(RefreshStateError) as failure:
                self.deliver(state, inputs)
            self.assertIsInstance(failure.exception.__cause__, OSError)
        committed = self.store.load()
        self.assertIsNone(committed.pending)
        self.assertIsNone(read_reservation(self.cache))
        with patch.object(publisher, "publish_remote_bound", side_effect=AssertionError("republish")):
            self.assertEqual(self.ack_only(committed), committed)
        self.assertEqual(self.store.load(), committed)


if __name__ == "__main__":
    unittest.main()
