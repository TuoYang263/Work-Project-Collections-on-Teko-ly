"""Offline SSH framing, trust configuration, failure and staging tests."""

import base64
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts import refresh_ssh_transport as transport
from scripts.refresh_delivery_reservation import DeliveryReservation, reserve_locked
from scripts.refresh_recovery import ObservationStatus
from scripts.refresh_state import RefreshStateError
from scripts.serving_cache_store import _publish_lock
from scripts.serving_snapshot_integrity import TABLES, json_bytes
from test_refresh_state import candidate, committed


class TestSSHTransport(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "cache"
        self.root.mkdir()
        self.manifest = b'{"test":true}\n'
        original = committed(candidate())
        self.expected = replace(
            original.delivery,
            manifest_sha256=hashlib.sha256(self.manifest).hexdigest(),
        )
        self.committed = replace(original, delivery=self.expected)
        self.source = Path(directory.name) / self.expected.gold_release_id
        for table in TABLES:
            (self.source / table).mkdir(parents=True)
            (self.source / table / "part-00000.parquet").write_bytes(table.encode())
        known = Path(directory.name) / "known_hosts"
        key = Path(directory.name) / "id_test"
        known.touch()
        key.touch()
        self.client = transport.SSHTransport(
            host="cache.example.test",
            user="operator",
            known_hosts=known,
            identity_file=key,
            remote_project="/srv/nyc pipeline",
            remote_python="/srv/venv/bin/python",
            cache_root="/srv/cache",
            max_bytes=1024 * 1024,
        )
        self.files = [
            {"table": table, "name": "part-00000.parquet", "size_bytes": len(table)}
            for table in TABLES
        ]
        self.request = {
            "version": 1,
            "operation": "publish",
            "candidate_id": self.committed.candidate_id,
            "expected": self.expected.as_active_pointer(),
            "predecessor": None,
            "manifest": base64.b64encode(self.manifest).decode("ascii"),
            "publication": {},
            "reconciliation": {},
            "files": self.files,
        }

    def loopback(self, command, *, stdin, stdout, timeout, check):
        # Exercise the serialized producer/receiver boundary without network.
        result = transport.receive(stdin, self.root, max_bytes=self.client.max_bytes)
        stdout.write(json_bytes(result))
        return subprocess.CompletedProcess(command, 0)

    def publish(self):
        return self.client.publish(
            self.source,
            self.manifest,
            {},
            {},
            candidate_id=self.committed.candidate_id,
            expected=self.expected,
            predecessor=None,
        )

    def frame(self, request=None, payload=None):
        if request is None:
            request = self.request
        if payload is None:
            payload = b"".join(table.encode() for table in TABLES)
        return io.BytesIO(json_bytes(request) + payload)

    def test_runtime_environment_config(self):
        env = {
            "NYC_V2_DELIVERY_" + name.upper(): str(getattr(self.client, name))
            for name in (
                "host",
                "user",
                "known_hosts",
                "identity_file",
                "remote_project",
                "remote_python",
                "cache_root",
                "max_bytes",
            )
        }
        client = transport.SSHTransport.from_environment(env)
        self.assertEqual(client, self.client)
        self.assertEqual(client.command(), self.client.command())
        automated = transport.SSHTransport.from_environment(
            {**env, "NYC_V2_DELIVERY_USE_AGENT": "false"}
        )
        self.assertIn("IdentityAgent=none", automated.command())
        self.assertNotIn("IdentityAgent=SSH_AUTH_SOCK", automated.command())
        for name in env:
            with self.subTest(missing=name):
                with self.assertRaises(RefreshStateError):
                    transport.SSHTransport.from_environment(
                        {k: v for k, v in env.items() if k != name}
                    )
        for field, value in (
            ("PORT", "65536"),
            ("PORT", "0"),
            ("TIMEOUT", "-1"),
            ("MAX_BYTES", "nan"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(RefreshStateError):
                    transport.SSHTransport.from_environment(
                        {**env, "NYC_V2_DELIVERY_" + field: value}
                    )

    def test_strict_host_key_and_literal_remote_command(self):
        command = self.client.command()
        for option in (
            "StrictHostKeyChecking=yes",
            "BatchMode=yes",
            "IdentitiesOnly=yes",
            "PreferredAuthentications=publickey",
            "UpdateHostKeys=no",
            "GlobalKnownHostsFile=/dev/null",
            "IdentityAgent=SSH_AUTH_SOCK",
            "ForwardAgent=no",
            "ClearAllForwardings=yes",
        ):
            self.assertIn(option, command)
        self.assertIn("-T", command)
        self.assertEqual(command[1:3], ["-F", "/dev/null"])
        self.assertEqual(command[-2], "operator@cache.example.test")
        self.assertIn("cd '/srv/nyc pipeline' && exec ", command[-1])
        self.assertIn("-m scripts.refresh_ssh_transport receive", command[-1])
        with self.assertRaises(RefreshStateError):
            replace(self.client, host="-oProxyCommand=bad").command()

    def test_publish_roundtrip_and_private_staging_cleanup(self):
        def publish_cache(
            root, source, manifest, publication, reconciliation, **kwargs
        ):
            self.assertEqual(root, self.root)
            self.assertNotEqual(source, self.source)
            self.assertEqual(source.name, self.expected.gold_release_id)
            self.assertEqual(manifest, self.manifest)
            self.assertEqual(kwargs["expected"], self.expected)
            self.assertEqual(kwargs["candidate_id"], self.committed.candidate_id)
            self.assertIsNone(kwargs["predecessor"])
            for table in TABLES:
                self.assertEqual(
                    (source / table / "part-00000.parquet").read_bytes(), table.encode()
                )
            return self.expected

        with patch.object(
            transport.subprocess, "run", side_effect=self.loopback
        ), patch.object(
            transport.publisher, "publish_remote_bound", side_effect=publish_cache
        ):
            self.assertEqual(self.publish(), self.expected)
        self.assertFalse(list((self.root / "staging").glob("ssh-*")))

    def test_acknowledgment_roundtrip(self):
        with patch.object(
            transport.subprocess, "run", side_effect=self.loopback
        ), patch.object(
            transport.publisher, "acknowledge_remote", return_value=self.expected
        ) as acknowledgment:
            self.assertEqual(self.client.acknowledge(self.committed), self.expected)
        acknowledgment.assert_called_once_with(self.root, self.committed)

    def test_observe_empty_and_reserved(self):
        with patch.object(transport.subprocess, "run", side_effect=self.loopback):
            self.assertIs(self.client.observe().status, ObservationStatus.ABSENT)
            with _publish_lock(self.root):
                reserve_locked(
                    self.root,
                    DeliveryReservation(
                        self.committed.candidate_id,
                        self.expected.activation_id,
                        None,
                    ),
                )
            with self.assertRaisesRegex(RefreshStateError, "reservation"):
                self.client.observe()

    def test_bind_initial_only_reviewed_identity(self):
        from scripts.refresh_recovery import CacheObservation
        from scripts.refresh_state_store import RefreshStateStore

        state_store = RefreshStateStore(self.root.parent / "refresh-state")
        before = state_store.initialize()
        with patch.object(
            transport.SSHTransport,
            "observe",
            return_value=CacheObservation(
                ObservationStatus.VERIFIED,
                self.expected,
            ),
        ):
            stale = replace(self.expected, plan_sha256="0" * 64)
            with self.assertRaisesRegex(RefreshStateError, "identity changed"):
                self.client.bind_initial(state_store, stale)
            self.assertEqual(state_store.load(), before)
            after = self.client.bind_initial(state_store, self.expected)
        self.assertEqual(after.initial_predecessor, self.expected)
        self.assertIsNone(after.committed)
        self.assertIsNone(after.pending)

    def test_receiver_cli_process(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.refresh_ssh_transport",
                "receive",
                "--cache-root",
                str(self.root),
                "--max-bytes",
                "1024",
            ],
            input=json_bytes({"version": 1, "operation": "observe"}),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        self.assertEqual(
            result.stdout,
            json_bytes(
                {
                    "version": 1,
                    "operation": "observe",
                    "status": "ABSENT",
                    "identity": None,
                }
            ),
        )

    def test_bad_inventory_no_publish(self):
        for bad in (
            [{**self.files[0], "name": "../part-x.parquet"}, *self.files[1:]],
            [*self.files, self.files[0]],
            [
                {**self.files[0], "size_bytes": self.client.max_bytes + 1},
                *self.files[1:],
            ],
            self.files[:-1],
        ):
            with self.subTest(bad=bad), patch.object(
                transport.publisher, "publish_remote_bound"
            ) as publish:
                with self.assertRaises(RefreshStateError):
                    transport.receive(
                        self.frame({**self.request, "files": bad}),
                        self.root,
                        max_bytes=self.client.max_bytes,
                    )
                publish.assert_not_called()
        self.assertFalse((self.root / "staging").exists())

    def test_interrupted_or_extra_payload_no_activation(self):
        complete = b"".join(table.encode() for table in TABLES)
        for payload in (complete[:-1], complete + b"extra"):
            with self.subTest(payload=payload[-8:]), patch.object(
                transport.publisher, "publish_remote_bound"
            ) as publish:
                with self.assertRaises(RefreshStateError):
                    transport.receive(
                        self.frame(payload=payload),
                        self.root,
                        max_bytes=self.client.max_bytes,
                    )
                publish.assert_not_called()
            self.assertFalse(list((self.root / "staging").glob("ssh-*")))
            self.assertFalse((self.root / "active.json").exists())

    def test_manifest_digest_failure_before_staging(self):
        request = {
            **self.request,
            "manifest": base64.b64encode(b"wrong").decode("ascii"),
        }
        with patch.object(transport.publisher, "publish_remote_bound") as publish:
            with self.assertRaisesRegex(RefreshStateError, "manifest digest"):
                transport.receive(
                    self.frame(request), self.root, max_bytes=self.client.max_bytes
                )
            publish.assert_not_called()
        self.assertFalse((self.root / "staging").exists())

    def test_wrong_identity_response_rejected(self):
        wrong = replace(self.expected, plan_sha256="0" * 64)
        with patch.object(
            transport.subprocess, "run", side_effect=self.loopback
        ), patch.object(
            transport.publisher, "publish_remote_bound", return_value=wrong
        ):
            with self.assertRaisesRegex(RefreshStateError, "identity mismatch"):
                self.publish()

    def test_connection_failure_and_timeout_no_automatic_retry(self):
        for error in (
            subprocess.CompletedProcess(["ssh"], 255),
            subprocess.TimeoutExpired(["ssh"], 1),
        ):
            with self.subTest(error=type(error).__name__):
                with patch.object(transport.subprocess, "run") as run:
                    if isinstance(error, Exception):
                        run.side_effect = error
                    else:
                        run.return_value = error
                    with self.assertRaisesRegex(
                        RefreshStateError, "reconcile before retry"
                    ):
                        self.publish()
                    run.assert_called_once()

    def test_malformed_or_trailing_response_rejected(self):
        for data in (b"\n", b'{"version":1}\nextra', b'{"version":1,"version":1}\n'):

            def invalid(command, *, stdin, stdout, timeout, check):
                stdout.write(data)
                return subprocess.CompletedProcess(command, 0)

            with self.subTest(data=data), patch.object(
                transport.subprocess, "run", side_effect=invalid
            ):
                with self.assertRaises(RefreshStateError):
                    self.client.observe()


if __name__ == "__main__":
    unittest.main()
