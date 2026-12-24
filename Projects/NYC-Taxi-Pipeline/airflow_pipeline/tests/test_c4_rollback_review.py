import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cloud-runtime"))
from rollback_review import review


class RollbackReviewTests(unittest.TestCase):
    def evidence(self, **changes):
        data = dict(cloud_fenced=True, cloud_write_status="NONE_PROVEN",
                    original_restore_verified=True, latest_restore_verified=False,
                    reconciled=False, no_pending_or_owner=True,
                    vps_and_external_effects_verified=True)
        data.update(changes)
        return json.dumps(data).encode()

    def check(self, raw):
        return review(raw, hashlib.sha256(raw).hexdigest())

    def test_original(self):
        self.assertEqual(self.check(self.evidence()), "REVIEW_ORIGINAL_RESTORE")

    def test_unknown(self):
        self.assertEqual(self.check(self.evidence(cloud_write_status="UNKNOWN")),
                         "RECONCILE_LATEST_CLOUD")

    def test_latest(self):
        self.assertEqual(self.check(self.evidence(cloud_write_status="WRITTEN",
                         reconciled=True, latest_restore_verified=True)), "REVIEW_LATEST_RESTORE")

    def test_invalid(self):
        for raw in (b"{}", b"[]", b'{"cloud_fenced":true,"cloud_fenced":false}',
                    self.evidence(cloud_fenced=1), self.evidence(extra=True)):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.check(raw)
        with self.assertRaises(ValueError):
            review(self.evidence(), "0" * 64)

    def test_cli(self):
        script = Path(__file__).resolve().parents[2] / "cloud-runtime/rollback_review.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            for fenced, code in ((True, 0), (False, 2)):
                raw = self.evidence(cloud_fenced=fenced)
                path.write_bytes(raw)
                result = subprocess.run([sys.executable, str(script), str(path),
                    "--expected-sha256", hashlib.sha256(raw).hexdigest()],
                    capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, code)
                self.assertIn("NO_AUTHORIZATION", result.stdout)
