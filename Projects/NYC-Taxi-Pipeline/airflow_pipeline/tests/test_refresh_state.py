"""Pure schema, durability, and cross-process concurrency tests; no AWS."""

from __future__ import annotations

import fcntl
import json
import multiprocessing
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts.gold_release_plan import build_gold_release_spec
from scripts.raw_revision_contract import RawRevisionReference, build_revision_key
from scripts.refresh_candidate import RefreshCandidate, build_refresh_candidate
from scripts.refresh_state import (
    CommittedWatermark,
    DeliveryIdentity,
    ExecutionBinding,
    PendingCandidate,
    RefreshState,
    RefreshStateError,
    state_from_dict,
    state_to_dict,
)
from scripts.refresh_state_store import (
    RefreshStateConflict,
    RefreshStateDurabilityError,
    RefreshStateStore,
)
from scripts.source_change_detection import (
    VerifiedSource,
    compare_source_metadata,
)
from scripts.source_discovery import DiscoveryResult, SourceMetadata

A, B = "a" * 64, "b" * 64


def candidate(months=("2026-10", "2026-11", "2026-12", "2027-01"), digest=A):
    return RefreshCandidate(
        months[1:],
        months[0],
        tuple(
            VerifiedSource(
                SourceMetadata(m, f"https://example.com/{m}", '"etag"', "date", 100),
                digest,
            )
            for m in months
        ),
    )


def references(value):
    result = []
    for source in value.sources:
        month = source.metadata.data_month
        key = build_revision_key(month, source.sha256)
        result.append(RawRevisionReference(
            month, "raw-bucket", source.sha256,
            key, f"raw-{month}", key + ".manifest.json", f"manifest-{month}",
        ))
    return tuple(result)


def pointer(binding):
    return {
        "schema_version": 1,
        "gold_release_id": binding.gold_release_id,
        "activation_id": "1" * 64,
        "audit_id": "2" * 32,
        "manifest_sha256": "3" * 64,
        "plan_sha256": "4" * 64,
        "release_metadata_sha256": "5" * 64,
        "logical_window": {
            "start": "2026-11-01",
            "end_exclusive": "2027-02-01",
            "anchor": "PICKUP_DATETIME",
        },
    }


def committed(value):
    binding = ExecutionBinding("nyc_taxi_medallion", "refresh-run")
    return CommittedWatermark(
        value, references(value), binding, DeliveryIdentity.from_active_pointer(pointer(binding))
    )


def competing_writer(directory, barrier, queue, digest):
    try:
        store = RefreshStateStore(Path(directory))
        barrier.wait(timeout=10)
        state = store.begin_candidate(candidate(digest=digest), expected_revision=0)
        queue.put(("ok", state.pending.candidate_id))
    except RefreshStateConflict:
        queue.put(("conflict", None))
    except Exception as exc:
        queue.put(("unexpected", repr(exc)))


def crash_at_replace(directory, after_replace):
    original_replace = os.replace

    def interrupt(source, destination):
        if after_replace:
            original_replace(source, destination)
        os._exit(23)

    store = RefreshStateStore(Path(directory))
    with patch("scripts.refresh_state_store.os.replace", side_effect=interrupt):
        store.begin_candidate(candidate(), expected_revision=0)


class TestRefreshStateSchema(unittest.TestCase):
    def test_roundtrip_initial_pending_and_committed(self):
        value = candidate()
        pending = PendingCandidate(value, references(value)[:2])
        for state in (
            RefreshState(),
            RefreshState(1, pending=pending),
            RefreshState(8, committed(value)),
            RefreshState(9, committed(value), PendingCandidate(candidate(digest=B))),
        ):
            with self.subTest(state=state):
                self.assertEqual(state_from_dict(state_to_dict(state)), state)

    def test_committed_sources_feed_existing_change_detection(self):
        value = candidate()
        state = RefreshState(8, committed(value))
        observed = DiscoveryResult(
            value.logical_months, value.boundary_month,
            tuple(s.metadata for s in value.sources),
        )
        self.assertIsNone(build_refresh_candidate(
            compare_source_metadata(observed, state.committed_sources)
        ))

    def test_delivery_matches_existing_gold_and_pointer(self):
        binding = ExecutionBinding("nyc_taxi_medallion", "refresh-run")
        self.assertEqual(binding.gold_release_id, build_gold_release_spec(
            dag_id=binding.dag_id, run_id=binding.run_id, base_dir="/tmp"
        )["release_id"])
        self.assertEqual(
            DeliveryIdentity.from_active_pointer(pointer(binding)).as_active_pointer(),
            pointer(binding),
        )

    def test_committed_rejects_mismatched_delivery_or_partial_pins(self):
        value = committed(candidate())
        for fields in (
            {"raw_references": value.raw_references[:-1]},
            {"delivery": replace(value.delivery, gold_release_id="another-release")},
            {"delivery": replace(value.delivery, window_end_exclusive="2027-03-01")},
            {"execution": None},
        ):
            with self.subTest(fields=fields), self.assertRaises(RefreshStateError):
                replace(value, **fields)

    def test_invalid_state_rejected(self):
        state = RefreshState(1, pending=PendingCandidate(candidate()))
        for name, value in (
            ("schema_version", 2),
            ("schema_version", True),
            ("revision", True),
            ("revision", -1),
            ("revision", 0),
            ("unexpected", "field"),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(RefreshStateError):
                record = state_to_dict(state)
                record[name] = value
                state_from_dict(record)

    def test_tampered_candidate_digest_or_run_identity_rejected(self):
        value = candidate()
        state = RefreshState(6, pending=PendingCandidate(
            value, references(value), ExecutionBinding("dag", "run")
        ))
        for field in ("candidate_id", "source_hash", "release_id"):
            with self.subTest(field=field), self.assertRaises(RefreshStateError):
                record = state_to_dict(state)
                if field == "candidate_id":
                    record["pending"]["candidate"]["candidate_id"] = "forged"
                elif field == "source_hash":
                    record["pending"]["candidate"]["sources"][0]["sha256"] = B
                else:
                    record["pending"]["execution"]["gold_release_id"] = "other"
                state_from_dict(record)

    def test_reference_contract_matches_ingestion_and_reader(self):
        ref = references(candidate())[0]
        record = ref.as_reader_reference()
        self.assertEqual(ref.raw_key, f"raw/nyc_tlc/yellow/revisions/2026/10/{A}.parquet")
        result = {**record, "raw_status": "REUSED", "manifest_status": "REUSED"}
        self.assertEqual(RawRevisionReference.from_ingestion_result(result), ref)
        self.assertEqual(
            build_revision_key(ref.data_month, ref.sha256, prefix="tmp/integration/r61d/" + "a" * 32),
            f"tmp/integration/r61d/{'a' * 32}/2026/10/{A}.parquet",
        )
        for field, bad in (
            ("raw_version_id", "null"),
            ("manifest_version_id", ""),
            ("manifest_version_id", " null "),
            ("raw_version_id", None),
            ("raw_key", "raw/legacy.parquet"),
            ("manifest_key", "tmp/integration/test.json"),
            ("sha256", B),
        ):
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                replace(ref, **{field: bad})

    def test_pending_rejects_bad_reference_sets(self):
        value = candidate()
        refs = references(value)
        for bad in (
            (refs[0], refs[0]),
            (refs[1], refs[0]),
            (references(candidate(digest=B))[0],),
            (refs[0], replace(refs[1], bucket="other")),
            (references(candidate(("2026-11", "2026-12", "2027-01", "2027-02")))[-1],),
        ):
            with self.subTest(bad=bad), self.assertRaises(RefreshStateError):
                PendingCandidate(value, bad)


class TestRefreshStateStore(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = RefreshStateStore(Path(self.temp.name) / "control" / "refresh")

    def initialize(self):
        return self.store.initialize()

    def begin(self, value=None):
        self.initialize()
        return self.store.begin_candidate(value or candidate(), expected_revision=0)

    def test_explicit_bootstrap_and_idempotent_initialize(self):
        with self.assertRaises(RefreshStateError):
            self.store.load()
        initial = self.initialize()
        self.assertEqual(initial, RefreshState())
        self.assertEqual(self.initialize(), initial)
        self.assertEqual(self.store.load(), initial)

    def test_restart_recovers_partial_references(self):
        state = self.begin()
        ref = references(state.pending.candidate)[2]
        state = self.store.record_raw_reference(
            state.pending.candidate_id, ref, expected_revision=state.revision
        )
        restarted = RefreshStateStore(self.store.directory).load()
        self.assertEqual(state, restarted)
        self.assertEqual(restarted.pending.raw_references, (ref,))
        self.assertFalse(restarted.pending.raw_ready)
        self.assertIsNone(restarted.committed)

    def test_same_content_replay_preserves_metadata_and_revision(self):
        state = self.begin()
        original = state.pending.candidate
        newer = replace(original, sources=(
            replace(original.sources[0], metadata=replace(
                original.sources[0].metadata, etag='"new"'
            )),
            *original.sources[1:],
        ))
        self.assertEqual(newer.candidate_id, original.candidate_id)
        self.assertEqual(self.store.begin_candidate(
            newer, expected_revision=state.revision
        ), state)

    def test_conflicting_candidate_and_stale_writer_rejected(self):
        state = self.begin()
        for revision in (0, state.revision):
            with self.assertRaises(RefreshStateConflict):
                self.store.begin_candidate(candidate(digest=B), expected_revision=revision)
        self.assertEqual(self.store.load(), state)

    def test_reference_is_frozen_and_replay_is_idempotent(self):
        state = self.begin()
        ref = references(state.pending.candidate)[0]
        state = self.store.record_raw_reference(
            state.pending.candidate_id, ref, expected_revision=state.revision
        )
        before = self.store.path.read_bytes()
        self.assertEqual(self.store.record_raw_reference(
            state.pending.candidate_id, ref, expected_revision=state.revision
        ), state)
        for changed in (
            replace(ref, raw_version_id="different"),
            replace(ref, manifest_version_id="different"),
        ):
            with self.assertRaises(RefreshStateConflict):
                self.store.record_raw_reference(
                    state.pending.candidate_id, changed, expected_revision=state.revision
                )
        self.assertEqual(self.store.path.read_bytes(), before)

    def test_wrong_candidate_or_digest_rejected(self):
        state = self.begin()
        ref = references(state.pending.candidate)[0]
        with self.assertRaises(RefreshStateConflict):
            self.store.record_raw_reference("wrong-id", ref, expected_revision=state.revision)
        with self.assertRaises(RefreshStateError):
            self.store.record_raw_reference(
                state.pending.candidate_id, references(candidate(digest=B))[0],
                expected_revision=state.revision,
            )
        self.assertEqual(self.store.load(), state)

    def test_execution_requires_all_pins_and_cannot_be_rebound(self):
        state = self.begin()
        cid = state.pending.candidate_id
        with self.assertRaises(RefreshStateError):
            self.store.bind_execution(cid, dag_id="dag", run_id="run", expected_revision=state.revision)
        for ref in reversed(references(state.pending.candidate)):
            state = self.store.record_raw_reference(cid, ref, expected_revision=state.revision)
        self.assertTrue(state.pending.raw_ready)
        self.assertEqual(state.pending.raw_references, references(state.pending.candidate))
        state = self.store.bind_execution(cid, dag_id="dag", run_id="run", expected_revision=state.revision)
        self.assertEqual(self.store.load(), state)
        self.assertEqual(self.store.bind_execution(
            cid, dag_id="dag", run_id="run", expected_revision=state.revision
        ), state)
        with self.assertRaises(RefreshStateConflict):
            self.store.bind_execution(cid, dag_id="dag", run_id="run2", expected_revision=state.revision)
        self.assertIsNone(state.committed)

    def test_expected_delivery_is_immutable_and_does_not_commit(self):
        state = self.begin()
        cid = state.pending.candidate_id
        binding = ExecutionBinding("dag", "run")
        delivery = DeliveryIdentity.from_active_pointer(pointer(binding))
        with self.assertRaises(RefreshStateError):
            self.store.bind_expected_delivery(cid, delivery, expected_revision=state.revision)
        for ref in references(state.pending.candidate):
            state = self.store.record_raw_reference(cid, ref, expected_revision=state.revision)
        state = self.store.bind_execution(cid, dag_id="dag", run_id="run", expected_revision=state.revision)
        with self.assertRaises(RefreshStateError):
            self.store.bind_expected_delivery(
                cid, replace(delivery, gold_release_id="wrong"), expected_revision=state.revision
            )
        state = self.store.bind_expected_delivery(cid, delivery, expected_revision=state.revision)
        self.assertEqual(self.store.load(), state)
        self.assertEqual(self.store.bind_expected_delivery(
            cid, delivery, expected_revision=state.revision
        ), state)
        with self.assertRaises(RefreshStateConflict):
            self.store.bind_expected_delivery(
                cid, replace(delivery, activation_id="6" * 64), expected_revision=state.revision
            )
        self.assertIsNone(self.store.load().committed)

    def test_existing_committed_is_preserved_when_revision_is_pending(self):
        self.initialize()
        # Synthetic prior accepted record, not a real publication or commit.
        old = RefreshState(8, committed(candidate()))
        self.store.path.write_text(json.dumps(state_to_dict(old)))
        with self.assertRaises(RefreshStateConflict):
            self.store.begin_candidate(candidate(), expected_revision=8)
        with self.assertRaises(RefreshStateConflict):
            self.store.begin_candidate(candidate(("2026-09", "2026-10", "2026-11", "2026-12")), expected_revision=8)
        state = self.store.begin_candidate(candidate(digest=B), expected_revision=8)
        self.assertEqual(state.committed, old.committed)
        self.assertEqual(state.revision, 9)
        self.assertEqual(state.pending.candidate, candidate(digest=B))

    def test_missing_state_or_missing_lock_cannot_bootstrap_again(self):
        self.begin()
        self.store.path.unlink()
        for action in (self.store.load, self.store.initialize):
            with self.assertRaises(RefreshStateError):
                action()
        self.assertFalse(self.store.path.exists())
        # Restore a state file only, with the lock removed, in this temp fixture.
        self.store.path.write_text(json.dumps(state_to_dict(RefreshState())))
        self.store.lock_path.unlink()
        for action in (self.store.load, self.store.initialize):
            with self.assertRaises(RefreshStateError):
                action()

    def test_corrupt_json_duplicate_keys_and_invalid_schema_fail_closed(self):
        state = self.begin()
        for data in (
            b"{broken",
            b'{"revision": 0, "revision": 1}',
            b'{"revision": NaN}',
            json.dumps({**state_to_dict(state), "schema_version": 9}).encode(),
        ):
            self.store.path.write_bytes(data)
            for action in (self.store.load, self.store.initialize):
                with self.assertRaises(RefreshStateError):
                    action()
            self.assertEqual(self.store.path.read_bytes(), data)

    def test_replace_failure_preserves_previous_state_and_cleans_temp(self):
        state = self.initialize()
        before = self.store.path.read_bytes()
        with patch("scripts.refresh_state_store.os.replace", side_effect=OSError("injected")):
            with self.assertRaises(OSError):
                self.store.begin_candidate(candidate(), expected_revision=0)
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(self.store.load(), state)
        self.assertEqual(list(self.store.directory.glob(".refresh-state-*.tmp")), [])

    def test_file_fsync_failure_before_replace_preserves_state(self):
        before = self.initialize()
        with patch("scripts.refresh_state_store.os.fsync", side_effect=[None, OSError("injected")]):
            with self.assertRaises(OSError):
                self.store.begin_candidate(candidate(), expected_revision=0)
        self.assertEqual(self.store.load(), before)
        self.assertEqual(list(self.store.directory.glob(".refresh-state-*.tmp")), [])

    def test_directory_fsync_failure_after_replace_requires_reload(self):
        self.initialize()
        with patch(
            "scripts.refresh_state_store._fsync_directory",
            side_effect=[None, OSError("injected")],
        ):
            with self.assertRaises(RefreshStateDurabilityError):
                self.store.begin_candidate(candidate(), expected_revision=0)
        recovered = self.store.load()
        self.assertEqual(recovered.revision, 1)
        self.assertEqual(recovered.pending.candidate, candidate())
        self.assertIsNone(recovered.committed)
        with self.assertRaises(RefreshStateConflict):
            self.store.begin_candidate(candidate(), expected_revision=0)
        self.assertEqual(self.store.begin_candidate(
            candidate(), expected_revision=recovered.revision
        ), recovered)

    def test_busy_lock_is_bounded_and_released(self):
        initial = self.initialize()
        with self.store.lock_path.open("rb") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(RefreshStateConflict):
                self.store.begin_candidate(candidate(), expected_revision=initial.revision)
        self.assertEqual(self.store.load(), initial)
        self.assertIsNotNone(self.store.begin_candidate(
            candidate(), expected_revision=0
        ).pending)

    def test_abrupt_process_exit_before_or_after_replace(self):
        ctx = multiprocessing.get_context("fork")
        for after_replace in (False, True):
            with self.subTest(after_replace=after_replace):
                # Independent directory per crash case.
                store = RefreshStateStore(Path(self.temp.name) / str(after_replace))
                store.initialize()
                worker = ctx.Process(
                    target=crash_at_replace, args=(store.directory, after_replace)
                )
                worker.start()
                worker.join(timeout=10)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=5)
                    self.fail("Crash worker did not exit")
                self.assertEqual(worker.exitcode, 23)
                state = store.load()
                self.assertIsNone(state.committed)
                self.assertEqual(state.revision, int(after_replace))
                if after_replace:
                    self.assertEqual(state.pending.candidate, candidate())
                else:
                    self.assertIsNone(state.pending)

    def test_two_processes_only_one_wins(self):
        self.initialize()
        ctx = multiprocessing.get_context("fork")
        barrier, queue = ctx.Barrier(2), ctx.Queue()
        workers = [
            ctx.Process(target=competing_writer, args=(self.store.directory, barrier, queue, digest))
            for digest in (A, B)
        ]
        for worker in workers:
            worker.start()
        try:
            outcomes = [queue.get(timeout=10) for _ in workers]
            self.assertCountEqual([status for status, _ in outcomes], ["ok", "conflict"])
            self.assertEqual(self.store.load().revision, 1)
            winner = next(value for status, value in outcomes if status == "ok")
            self.assertEqual(self.store.load().pending.candidate_id, winner)
        finally:
            for worker in workers:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=5)
            queue.close()
            queue.join_thread()


if __name__ == "__main__":
    unittest.main()
