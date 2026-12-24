"""Offline cutover receipt contract; no production operations."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cloud-runtime"))
from runtime_guard import check_cutover_receipt


class CutoverReceiptTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(instance_id="i-12345678", volume_id="vol-12345678", filesystem_uuid="uuid")
        self.receipt = dict(self.config, schema=1, writer="ec2", backup_manifest_sha256="a"*64,
                            restore_evidence_sha256="b"*64, fence_evidence_sha256="c"*64,
                            approval_evidence_sha256="d"*64)

    def test_valid(self):
        check_cutover_receipt(self.receipt, self.config)

    def test_missing_fields(self):
        for key in self.receipt:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_cutover_receipt({k:v for k,v in self.receipt.items() if k != key}, self.config)

    def test_invalid_fields(self):
        for key in self.receipt:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_cutover_receipt(dict(self.receipt, **{key: None}), self.config)

    def test_wrong_target(self):
        for key in self.config:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_cutover_receipt(dict(self.receipt, **{key: "other"}), self.config)

    def test_wrong_writer_and_schema(self):
        for change in ({"writer":"wsl"}, {"schema":True}, {"extra":True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_cutover_receipt(dict(self.receipt, **change), self.config)
