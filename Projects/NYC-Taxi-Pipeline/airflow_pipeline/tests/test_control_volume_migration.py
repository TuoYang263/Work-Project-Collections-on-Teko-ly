"""Offline copy, identity and retired host-path guards."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.migrate_control_volume import copy_control, inventory, inventory_digest
from scripts.refresh_state import PendingCandidate, RefreshState, RefreshStateError, state_to_dict
from scripts.refresh_state_store import RefreshStateStore
from scripts.run_evidence import evidence_write_lock
from test_refresh_state import B, candidate, committed


class TestControlVolumeMigration(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source = root / "old"
        self.target = root / "new"
        self.target.mkdir()
        (self.source / "refresh").mkdir(parents=True)
        (self.source / "run_evidence" / ".locks").mkdir(parents=True)
        self.state = self.source / "refresh" / "refresh_state.json"
        self.state.write_text(json.dumps(state_to_dict(RefreshState(9, committed(candidate())))))
        (self.source / "refresh" / ".refresh_state.lock").touch()
        (self.source / "run_evidence" / ".locks" / "run.lock").touch()
        (self.source / "run_evidence" / "legacy.json").write_bytes(b"old evidence\n")
        (self.source / "run_evidence" / "v2").mkdir()
        (self.source / "run_evidence" / "v2" / "run.json").write_bytes(b"certified evidence\n")

    def copy(self, **overrides):
        args = {
            "revision": 9,
            "state_digest": hashlib.sha256(self.state.read_bytes()).hexdigest(),
            "tree_digest": inventory_digest(inventory(self.source)),
            "uid": os.getuid(),
            "gid": os.getgid(),
        }
        args.update(overrides)
        copy_control(self.source, self.target, **args)

    def test_exact_copy_and_readback(self):
        before = inventory(self.source)
        self.copy()
        self.assertEqual(inventory(self.target), before)
        self.assertEqual(inventory(self.source), before)
        state = RefreshStateStore(self.target / "refresh").load()
        self.assertEqual(state.revision, 9)
        self.assertIsNone(state.pending)
        self.assertEqual(state.committed, committed(candidate()))
        self.assertEqual((self.target / "refresh").stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.target / "refresh" / "refresh_state.json").stat().st_mode & 0o777, 0o600)

    def test_nonempty_target_not_overwritten(self):
        path = self.target / "existing"
        path.write_text("keep")
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.copy()
        self.assertEqual(path.read_text(), "keep")

    def test_wrong_revision_and_digests_fail_before_copy(self):
        for kwargs in ({"revision": 8}, {"state_digest": "0"*64}, {"tree_digest": "0"*64}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.copy(**kwargs)
            self.assertEqual(list(self.target.iterdir()), [])

    def test_pending_candidate_rejected(self):
        state = RefreshState(9, committed(candidate()), PendingCandidate(candidate(digest=B)))
        self.state.write_text(json.dumps(state_to_dict(state)))
        with self.assertRaisesRegex(ValueError, "pending candidate"):
            self.copy()
        self.assertEqual(list(self.target.iterdir()), [])

    def test_symlink_refused(self):
        (self.source / "run_evidence" / "unsafe").symlink_to(self.state)
        with self.assertRaisesRegex(ValueError, "Unexpected control entry"):
            self.copy()

    def test_missing_stable_lock_refused(self):
        (self.source / "refresh" / ".refresh_state.lock").unlink()
        with self.assertRaisesRegex(ValueError, "Missing refresh lock"):
            self.copy()

    def test_retired_host_path_blocks_bootstrap_and_evidence_writes(self):
        marker = self.target / ".control-volume-migrated"
        marker.touch()
        store = RefreshStateStore(self.target / "refresh")
        with self.assertRaisesRegex(RefreshStateError, "migrated"):
            store.initialize()
        with self.assertRaisesRegex(RefreshStateError, "migrated"):
            store.load()
        with self.assertRaisesRegex(RuntimeError, "migrated"):
            with evidence_write_lock("run", directory=self.target / "run_evidence"):
                self.fail("Retired evidence lock acquired")
        self.assertEqual(list(self.target.iterdir()), [marker])
