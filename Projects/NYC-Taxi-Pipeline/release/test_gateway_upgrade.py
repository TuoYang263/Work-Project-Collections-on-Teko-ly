"""Gateway replacement tests on temporary files; no host configuration touched."""
import contextlib
import fcntl
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import upgrade_vps_gateway as upgrade


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.lib, self.state, self.stage = [base / name for name in ("lib", "state", "stage")]
        for path in (self.lib, self.state, self.stage):
            path.mkdir()
        self.old = b"old = True\n"
        self.new = b"new = True\n"
        self.engine = self.lib / "deploy_serving.py"
        self.engine.write_bytes(self.old)
        self.backup = self.lib / "deploy_serving.c2-3.backup"
        (self.state / "deploy.lock").touch()
        (self.lib / "vps_gateway.py").write_bytes(b"pass\n")
        (self.stage / "vps_gateway.py").write_bytes(b"pass\r\n")
        (self.stage / "deploy_serving.py").write_bytes(self.new.replace(b"\n", b"\r\n"))
        for target, value in {
            "LIB": self.lib, "STATE": self.state,
            "OLD_ENGINE_SHA256": hashlib.sha256(self.old).hexdigest(),
        }.items():
            manager = patch.object(upgrade, target, value)
            manager.start()
            self.addCleanup(manager.stop)
        # Production requires root-owned absolute paths; unit tests exercise the
        # transaction in an unprivileged temporary directory instead.
        for manager in (patch.object(upgrade.os, "geteuid", return_value=0),
                        patch.object(upgrade, "trusted")):
            manager.start()
            self.addCleanup(manager.stop)

    def perform(self):
        with contextlib.redirect_stdout(io.StringIO()):
            upgrade.upgrade(self.stage)

    def test_atomic_upgrade_and_idempotent_retry(self):
        self.perform()
        self.assertEqual(self.engine.read_bytes(), self.new)
        self.assertEqual(self.backup.read_bytes(), self.old)
        self.assertEqual(self.backup.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.engine.stat().st_mode & 0o777, 0o644)
        self.perform()
        self.assertEqual(self.backup.read_bytes(), self.old)
        self.assertEqual([p.name for p in self.state.iterdir()], ["deploy.lock"])

    def test_pending_journal_blocks_upgrade(self):
        (self.state / "pending.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "Unresolved deployment journal"):
            self.perform()
        self.assertEqual(self.engine.read_bytes(), self.old)
        self.assertFalse(self.backup.exists())

    def test_active_lock_blocks_upgrade(self):
        with (self.state / "deploy.lock").open("r+") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "Deployment active"):
                self.perform()
        self.assertEqual(self.engine.read_bytes(), self.old)

    def test_unexpected_old_engine_blocks_upgrade(self):
        self.engine.write_text("different = True\n")
        with self.assertRaisesRegex(RuntimeError, "not the verified C2.3 baseline"):
            self.perform()
        self.assertFalse(self.backup.exists())

    def test_changed_gateway_entrypoint_blocks_upgrade(self):
        (self.stage / "vps_gateway.py").write_text("different = True\n")
        with self.assertRaisesRegex(RuntimeError, "entrypoint differs"):
            self.perform()
        self.assertEqual(self.engine.read_bytes(), self.old)


if __name__ == "__main__":
    unittest.main()
