"""Privileged boundary tests: no Docker/SSH or root execution."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import deploy_serving as ds
import release_cli as cli
import vps_gateway as gw
from test_release import manifest, COMPOSE, COMMIT


class GatewayTests(unittest.TestCase):
    def make_request(self, action="status", **fields):
        return {"action": action, "gateway_sha256": gw.gateway_fingerprint(),
                "compose_sha256": COMPOSE, **fields}

    def parse(self, request):
        return gw.parse_request(json.dumps(request).encode(), gw.gateway_fingerprint())

    def test_gateway_fingerprints_match(self):
        self.assertEqual(cli.gateway_fingerprint(), gw.gateway_fingerprint())

    def test_valid_status_and_deploy(self):
        self.assertEqual(self.parse(self.make_request())["action"], "status")
        self.assertEqual(self.parse(self.make_request("deploy", manifest=manifest(),
                        expected_snapshot="a" * 64, exercise=False))["action"], "deploy")

    def test_valid_recovery(self):
        self.assertEqual(self.parse(self.make_request("recover", commit=COMMIT))["commit"], COMMIT)

    def test_host_config_override_rejected(self):
        for extra in ({"config":{"project_dir":"/tmp/evil"}}, {"command":"bash"},
                      {"env_file":"/etc/shadow"}, {"state_dir":"/root"}):
            with self.subTest(extra=extra), self.assertRaises(ds.ReleaseError):
                self.parse(self.make_request(**extra))

    def test_invalid_action_and_version_rejected(self):
        with self.assertRaises(ds.ReleaseError):
            self.parse(self.make_request("exec"))
        req = self.make_request()
        req["gateway_sha256"] = "0"*64
        with self.assertRaisesRegex(ds.ReleaseError, "version differs"):
            self.parse(req)

    def test_large_request_rejected(self):
        with self.assertRaisesRegex(ds.ReleaseError, "too large"):
            gw.parse_request(b"x" * (gw.MAX_REQUEST + 1), gw.gateway_fingerprint())

    def test_malformed_deploy_rejected(self):
        for fields in ({"manifest": manifest(), "expected_snapshot": "x", "exercise": False},
                       {"manifest": manifest(), "expected_snapshot": "a"*64, "exercise": "yes"},
                       {"manifest": {}, "expected_snapshot": "a"*64, "exercise": False}):
            with self.subTest(fields=fields), self.assertRaises(ds.ReleaseError):
                self.parse(self.make_request("deploy", **fields))

    def test_cli_uses_only_fixed_no_argument_sudo_command(self):
        with patch.object(cli.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 0, stdout='{"live":{}}')) as run:
            self.assertEqual(cli.remote({"ssh_host":"nyc-v2"}, "status", {"compose_sha256":COMPOSE}), {"live":{}})
        args, kwargs = run.call_args
        self.assertEqual(args[0][-1], "sudo -n /usr/local/libexec/nyc-v2-serving-release/vps_gateway.py")
        self.assertEqual(json.loads(kwargs["input"]), self.make_request())
        self.assertIn("StrictHostKeyChecking=yes", args[0])
        self.assertIn("BatchMode=yes", args[0])

    def test_local_config_cannot_choose_vps_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps({"ssh_host":"nyc-v2"}))
            self.assertEqual(cli.load_config(p), {"ssh_host":"nyc-v2"})
            p.write_text(json.dumps({"ssh_host":"nyc-v2","state_dir":"/tmp"}))
            with self.assertRaises(ds.ReleaseError):
                cli.load_config(p)

    def test_normalized_compose_hash_equal_lf_crlf(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"lf", Path(d)/"crlf"
            a.write_bytes(b"services:\n  api:\n    image: test")
            b.write_bytes(b"services:\r\n  api:\r\n    image: test")
            self.assertEqual(ds.compose_digest(a), ds.compose_digest(b))


if __name__ == "__main__":
    unittest.main()
