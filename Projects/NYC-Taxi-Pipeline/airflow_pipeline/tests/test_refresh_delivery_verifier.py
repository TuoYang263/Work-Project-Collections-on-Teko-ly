"""Adapter tests with mocked existing certification primitives."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace

from scripts.refresh_delivery_verifier import observe_cache, verify_certified_active
from scripts.refresh_recovery import ObservationStatus
from scripts.refresh_state import DeliveryIdentity, ExecutionBinding
from test_refresh_state import pointer

MODULE = 'scripts.refresh_delivery_verifier'


class TestDeliveryVerifier(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pointer = pointer(ExecutionBinding('dag', 'run'))
        self.identity = DeliveryIdentity.from_active_pointer(self.pointer)

    def test_missing_root_is_invalid(self):
        self.assertEqual(observe_cache(self.root / 'missing').status,
                         ObservationStatus.INVALID)

    def test_empty(self):
        self.assertEqual(observe_cache(self.root).status, ObservationStatus.ABSENT)

    def test_invalid_readback(self):
        for error in (ValueError('bad hash'), OSError('read failed'), KeyError('tables')):
            with self.subTest(error=error), patch(MODULE + '.activation._read_active', side_effect=error):
                self.assertEqual(observe_cache(self.root).status, ObservationStatus.INVALID)

    def test_verified_identity_is_not_lineage_evidence(self):
        with patch(MODULE + '.activation._read_active', return_value=self.pointer):
            observed = observe_cache(self.root)
        self.assertEqual(observed.identity, self.identity)
        self.assertIsNone(observed.evidence)

    def verify(self, rebuilt, readbacks=None, error=None):
        with patch(MODULE + '.activation._read_active', side_effect=readbacks,
                   return_value=self.pointer), patch(MODULE + '.activation._release_directory',
                   return_value=self.root), patch(MODULE + '.validate_certified_release',
                   return_value={}, side_effect=error) as certify, patch(
                   MODULE + '.activation._pointer', return_value=rebuilt):
            result = verify_certified_active(self.root, b'manifest', {}, {})
            certify.assert_called_once_with(self.root, b'manifest', {}, {})
            return result

    def test_certified_match(self):
        self.assertEqual(self.verify(self.pointer), self.identity)

    def test_certified_mismatch(self):
        with self.assertRaises(ValueError):
            self.verify(replace(self.identity, activation_id='9'*64).as_active_pointer())

    def test_certification_failure(self):
        with self.assertRaises(ValueError):
            self.verify(self.pointer, error=ValueError('bad certificate'))

    def test_active_changed(self):
        with self.assertRaises(ValueError):
            self.verify(self.pointer, [self.pointer, None])
