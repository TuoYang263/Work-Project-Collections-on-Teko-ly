import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cloud-runtime"))
from runtime_guard import rollback_decision


class RollbackTests(unittest.TestCase):
    def decision(self, **changes):
        args = dict(cloud_fenced=True, cloud_write_status="NONE_PROVEN",
                    original_restore_verified=True, latest_restore_verified=False,
                    reconciled=False, no_pending_or_owner=True,
                    vps_and_external_effects_verified=True)
        args.update(changes)
        return rollback_decision(**args)

    def test_original(self):
        self.assertEqual(self.decision(), "REVIEW_ORIGINAL_RESTORE")
        self.assertEqual(self.decision(original_restore_verified=False), "BLOCK_ORIGINAL_RESTORE")

    def test_fence(self):
        for value in (False, None, 1, "true"):
            self.assertEqual(self.decision(cloud_fenced=value), "BLOCK_CLOUD_WRITER")

    def test_recovery(self):
        for field in ("no_pending_or_owner", "vps_and_external_effects_verified"):
            self.assertEqual(self.decision(**{field: False}), "RECONCILE_EXISTING_RECOVERY")

    def test_latest(self):
        for status in ("WRITTEN", "UNKNOWN"):
            self.assertEqual(self.decision(cloud_write_status=status), "RECONCILE_LATEST_CLOUD")
            self.assertEqual(self.decision(cloud_write_status=status, reconciled=True), "RECONCILE_LATEST_CLOUD")
            self.assertEqual(self.decision(cloud_write_status=status, reconciled=True, latest_restore_verified=True), "REVIEW_LATEST_RESTORE")

    def test_invalid(self):
        self.assertEqual(self.decision(cloud_write_status=None), "BLOCK_UNKNOWN_STATUS")
