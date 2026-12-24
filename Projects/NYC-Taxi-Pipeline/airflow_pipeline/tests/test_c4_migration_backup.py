"""Offline C4 evidence contracts. No Docker, credentials, AWS or live database."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import c4_migration_backup as backup
from scripts.refresh_state import ExecutionBinding, ExecutionOwner, PendingCandidate, RefreshState, state_to_dict
from test_refresh_state import candidate, committed


class TestC4MigrationBackup(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "backup"
        self.root.mkdir(mode=0o700)
        for directory in ("data/control/refresh", "data/control/run_evidence",
                          "data/delta", "data/raw", "data/staging", "logs",
                          "historical_logs/scheduler", "historical_logs/dag-processor", "db"):
            (self.root / directory).mkdir(parents=True, mode=0o700)
        for directory in ("data/control", "data/control/refresh"):
            (self.root / directory).chmod(0o700)
        self.state = RefreshState(8, committed(candidate()))
        self.write_state(self.state)
        self.write("data/control/refresh/.refresh_state.lock", b"")
        self.write("data/delta/part.parquet", b"synthetic-delta")
        self.write("data/raw/raw.parquet", b"synthetic-raw")
        self.write("data/staging/evidence.json", b"{}")
        self.write("logs/worker.log", b"synthetic")
        self.write("historical_logs/scheduler/scheduler.log", b"synthetic")
        self.write("historical_logs/dag-processor/processor.log", b"synthetic")
        self.write("db/airflow.dump", b"PGDMP-synthetic-not-a-real-archive")
        self.write("db/schema.sql", b"-- PostgreSQL database dump\nCREATE TABLE dag(id int);\n-- PostgreSQL database dump complete\n")
        rows = [{"kind": "database", "name": "airflow", "major": 13,
                 "encoding": "UTF8", "collation": "C", "ctype": "C"}]
        rows += [{"kind": "table", "schema": "public", "name": t, "rows": 1,
                  "sha256": "a" * 64} for t in sorted(backup.REQUIRED_TABLES)]
        rows += [{"kind": "sequence", "schema": "public", "name": "test_seq",
                  "last_value": 1, "is_called": True}]
        self.rows = rows
        self.write("db/fingerprint.jsonl", self.fingerprint_bytes(rows))
        self.target = Path(self.temp.name) / "restore"
        self.source = Path(self.temp.name) / "source"
        self.source.mkdir(mode=0o700)
        for name in backup.TREES:
            shutil.copytree(self.root / name, self.source / name)
        self.source_digest = backup.observe_source(self.source)

    def fingerprint_bytes(self, rows):
        return b"".join(backup.json_bytes(r) for r in rows)

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        path.chmod(0o600)

    def write_state(self, state):
        self.write("data/control/refresh/refresh_state.json", backup.json_bytes(state_to_dict(state)))

    def seal(self, **overrides):
        args = {"revision": self.state.revision,
                "state_sha256": backup.digest((self.root / "data/control/refresh/refresh_state.json").read_bytes()),
                "vps_pointer": self.state.committed.delivery.as_active_pointer(),
                "source_commit": "a" * 40, "worker_image": "sha256:" + "b" * 64,
                "policy_sha256": "c" * 64, "source_tree_digest": self.source_digest}
        args.update(overrides)
        return backup.seal(self.root, **args)

    def restore(self):
        sha = self.seal()
        self.target.mkdir(mode=0o700)
        for name in backup.TREES + ("db",):
            shutil.copytree(self.root / name, self.target / name)
        (self.target / "db/airflow.dump").unlink()
        return sha

    def test_roundtrip_exact_restore(self):
        sha = self.restore()
        result = backup.verify_restore(self.root, self.target, sha)
        self.assertEqual(result["revision"], 8)
        self.assertEqual(result["tables"], 4)
        self.assertEqual(result["status"], "STAGED_RESTORE_EVIDENCE_MATCHES_NOT_LAUNCH_APPROVAL")

    def test_state_revision_and_digest_mismatch(self):
        for args in ({"revision": 7}, {"state_sha256": "e" * 64}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.seal(**args)
        self.assertFalse((self.root / backup.MANIFEST).exists())

    def test_source_inventory_differs_from_staging(self):
        self.write("data/delta/part.parquet", b"omitted or changed data")
        with self.assertRaises(ValueError):
            self.seal()
        self.assertFalse((self.root / backup.MANIFEST).exists())

    def test_explicit_retired_control_exclusion_only(self):
        old = self.source / "data/control.pre-volume-20261220"
        old.mkdir()
        (old / "old.json").write_text("{}")
        with self.assertRaises(ValueError):
            backup.observe_source(self.source)
        with self.assertRaises(ValueError):
            backup.observe_source(self.source, ["data/delta"])
        name = "data/control.pre-volume-20261220"
        expected = backup.observe_source(self.source, [name])
        self.assertEqual(expected, self.source_digest)
        sha = self.seal(source_tree_digest=expected, exclusions=[name])
        self.assertEqual(backup.verify_backup(self.root, sha)["retired_control_exclusions"], [name])

    def test_vps_identity_mismatch(self):
        pointer = self.state.committed.delivery.as_active_pointer()
        pointer["activation_id"] = "e" * 64
        with self.assertRaises(ValueError):
            self.seal(vps_pointer=pointer)

    def test_pending_candidate_blocked(self):
        self.write_state(RefreshState(9, self.state.committed, PendingCandidate(candidate(digest="b"*64))))
        changed = self.root / "data/control/refresh/refresh_state.json"
        shutil.copy2(changed, self.source / "data/control/refresh/refresh_state.json")
        with self.assertRaises(ValueError):
            self.seal(revision=9, source_tree_digest=backup.observe_source(self.source))

    def test_manual_owner_and_committed_unreleased_owner_blocked(self):
        for owner in (ExecutionOwner.manual(ExecutionBinding("dag", "manual")),
                      ExecutionOwner.refresh(self.state.committed.candidate_id)):
            self.write_state(RefreshState(9, self.state.committed, execution_owner=owner))
            shutil.copy2(self.root / "data/control/refresh/refresh_state.json",
                         self.source / "data/control/refresh/refresh_state.json")
            with self.subTest(owner=owner.kind), self.assertRaises(ValueError):
                self.seal(revision=9, source_tree_digest=backup.observe_source(self.source))

    def test_legacy_or_secret_tree_rejected(self):
        for name in ("control.pre-volume-old", ".env"):
            path = self.root / "data" / name
            path.touch()
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.seal()
            path.unlink()

    def test_symlink_and_hardlink_rejected(self):
        path = self.root / "data/delta/extra"
        original = self.root / "data/delta/part.parquet"
        path.symlink_to(original)
        with self.assertRaises(ValueError):
            self.seal()
        path.unlink()
        os.link(original, path)
        with self.assertRaises(ValueError):
            self.seal()

    def test_missing_nested_mount_blocked(self):
        shutil.rmtree(self.root / "data/delta")
        with self.assertRaises(ValueError):
            self.seal()

    def test_unexpected_postgres_files_blocked(self):
        self.write("db/PG_VERSION", b"13")
        with self.assertRaises(ValueError):
            self.seal()

    def test_invalid_archive_blocked(self):
        self.write("db/airflow.dump", b"not-a-custom-dump")
        with self.assertRaises(ValueError):
            self.seal()

    def test_backup_cannot_be_resealed_or_verified_with_other_digest(self):
        sha = self.seal()
        with self.assertRaises(ValueError):
            self.seal()
        with self.assertRaises(ValueError):
            backup.verify_backup(self.root, "e" * 64)
        self.assertEqual(backup.verify_backup(self.root, sha)["control"]["revision"], 8)

    def test_backup_tamper_detected(self):
        sha = self.seal()
        self.write("data/delta/part.parquet", b"changed")
        with self.assertRaises(ValueError):
            backup.verify_backup(self.root, sha)

    def test_restore_modes_missing_files_and_extra_files(self):
        sha = self.restore()
        path = self.target / "data/delta/part.parquet"
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            backup.verify_restore(self.root, self.target, sha)
        path.chmod(0o600)
        path.unlink()
        with self.assertRaises(ValueError):
            backup.verify_restore(self.root, self.target, sha)
        shutil.copy2(self.root / "data/delta/part.parquet", path)
        (self.target / "logs/extra").touch()
        with self.assertRaises(ValueError):
            backup.verify_restore(self.root, self.target, sha)

    def test_restore_database_rows_sequence_and_schema_mismatch(self):
        sha = self.restore()
        path = self.target / "db/fingerprint.jsonl"
        for key, index, value in (("rows", 1, 2), ("sha256", 1, "e"*64),
                                  ("last_value", -1, 2), ("is_called", -1, False)):
            changed = [dict(r) for r in self.rows]
            changed[index][key] = value
            path.write_bytes(self.fingerprint_bytes(changed))
            with self.subTest(key=key), self.assertRaises(ValueError):
                backup.verify_restore(self.root, self.target, sha)
        path.write_bytes(self.fingerprint_bytes(self.rows))
        with (self.target / "db/schema.sql").open("ab") as f:
            f.write(b"ALTER TABLE dag ADD COLUMN x int;\n")
        with self.assertRaises(ValueError):
            backup.verify_restore(self.root, self.target, sha)

    def test_fingerprint_order_irrelevant_but_duplicates_and_wrong_major_fail(self):
        sha = self.restore()
        path = self.target / "db/fingerprint.jsonl"
        path.write_bytes(self.fingerprint_bytes(list(reversed(self.rows))))
        backup.verify_restore(self.root, self.target, sha)
        for rows in (self.rows + [self.rows[0]], [dict(self.rows[0], major=15)] + self.rows[1:],
                     self.rows[:-2], self.rows + [{"kind": "unsupported"}]):
            path.write_bytes(self.fingerprint_bytes(rows))
            with self.assertRaises(ValueError):
                backup.verify_restore(self.root, self.target, sha)

    def test_schema_random_restriction_token(self):
        sha = self.restore()
        path = self.target / "db/schema.sql"
        raw = path.read_bytes()
        path.write_bytes(b"\\restrict abc123\n" + raw + b"\\unrestrict abc123\n")
        self.assertEqual(backup.verify_restore(self.root, self.target, sha)["tables"], 4)
        path.write_bytes(b"\\restrict abc123\n" + raw + b"\\unrestrict xyz\n")
        with self.assertRaises(ValueError):
            backup.verify_restore(self.root, self.target, sha)

    def test_nonprivate_root_and_control_modes_rejected(self):
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            self.seal()
        self.root.chmod(0o700)
        (self.root / "data/control/refresh/refresh_state.json").chmod(0o644)
        with self.assertRaises(ValueError):
            self.seal()


if __name__ == "__main__":
    unittest.main()
