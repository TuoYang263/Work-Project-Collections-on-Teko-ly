"""Offline release contract tests; never use Docker, network, AWS or a real VPS."""
import contextlib
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, call

import deploy_serving as ds
import release_cli as cli


COMMIT = "a" * 40
OLD = {name: "sha256:" + digit * 64 for name, digit in zip(ds.SERVICES, "12")}
NEW = {name: "sha256:" + digit * 64 for name, digit in zip(ds.SERVICES, "34")}
INPUTS = {name: digit * 64 for name, digit in zip(ds.SERVICES, "56")}
COMPOSE = "7" * 64
CONFIG = "8" * 64
TAG = "nyc-v2-deploy-" + COMMIT[:12] + "-" + "b" * 12


def manifest():
    return {
        "schema_version": 2, "platform": ds.PLATFORM, "repository": ds.REPOSITORY, "commit": COMMIT,
        "tag": TAG, "run_id": 11, "run_attempt": 1, "deployment_id": 22,
        "compose_sha256": COMPOSE,
        "images": {name: {"input_sha256": INPUTS[name], "ci_image_id": NEW[name], "config_digest": NEW[name],
                           "ref": ds.REGISTRY + name + "@" + "sha256:" + digit * 64}
                   for name, digit in zip(ds.SERVICES, "cd")},
    }


class FakeRuntime(ds.Runtime):
    def __init__(self, path):
        self.directory = path
        self.state = path / "deployed.json"
        self.pending = path / "pending.json"
        self.expected_compose = COMPOSE
        self.live = OLD.copy()
        self.config_sha256 = CONFIG
        self.calls = []
        self.refs = {}
        self.fail_candidate = False
        self.fail_rollback = False
        self.fail_pull = False
        self.activation = "a1"
        self.advance_activation = False
        self.drift_pull = False
        self.containerd = False

    def contract(self):
        pass

    def live_ids(self):
        return self.live.copy()

    def smoke(self, expected, **kwargs):
        self.calls.append(("smoke", expected.copy()))
        ds.require(self.live == expected, "mismatched live image")
        if self.fail_candidate and self.live != OLD:
            raise ds.ReleaseError("unhealthy candidate")
        return self.activation

    def pull(self, name, entry, commit):
        self.calls.append(("pull", name))
        if self.fail_pull:
            raise ds.ReleaseError("invalid digest")
        local_id = entry["ref"].split("@")[1] if self.containerd else entry["config_digest"]
        self.refs[entry["ref"]] = local_id
        if self.drift_pull:
            self.config_sha256 = "9" * 64
        return local_id

    def backup(self, snapshot):
        refs = {name: "old-" + name for name in ds.SERVICES}
        self.refs.update({refs[name]: identity for name, identity in snapshot["live"].items()})
        return refs

    def image_id(self, ref):
        return self.refs[ref]

    def apply(self, names, refs, path, expected_config):
        self.calls.append(("apply", tuple(names)))
        if path.name.startswith("rollback") and self.fail_rollback:
            raise ds.ReleaseError("rollback unavailable")
        ds.require(self.config_sha256 == expected_config, "config changed")
        for name in names:
            self.live[name] = self.refs[refs[name]]
        if self.advance_activation:
            self.activation = "a2"


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runtime = FakeRuntime(Path(self.tmp.name))

    def deploy(self, value=None, exercise=False):
        before = ds.digest(self.runtime.snapshot())
        with contextlib.redirect_stderr(io.StringIO()):
            return self.runtime.deploy(value or manifest(), before, exercise)

    def test_initial_release_and_state(self):
        self.assertEqual(self.deploy()["outcome"], "success")
        self.assertEqual(self.runtime.live, NEW)
        self.assertEqual(ds.read_json(self.runtime.state)["commit"], COMMIT)
        self.assertFalse(self.runtime.pending.exists())

    def test_containerd_release_saves_actual_local_ids(self):
        self.runtime.containerd = True
        value = manifest()
        expected = {name: entry["ref"].split("@")[1] for name, entry in value["images"].items()}
        self.assertEqual(self.deploy(value)["outcome"], "success")
        self.assertEqual(self.runtime.live, expected)
        state = ds.read_json(self.runtime.state)
        for name in ds.SERVICES:
            self.assertEqual(state["images"][name]["image_id"], expected[name])
            self.assertEqual(state["images"][name]["config_digest"], NEW[name])
            self.assertNotIn("image_id", value["images"][name])
        self.assertEqual(self.deploy(value)["outcome"], "no_change")

    def test_containerd_rollback_restores_exact_old_local_ids(self):
        self.runtime.containerd = True
        value = manifest()
        expected = {name: entry["ref"].split("@")[1] for name, entry in value["images"].items()}
        self.assertEqual(self.deploy(value, exercise=True)["outcome"], "rolled_back")
        self.assertIn(("smoke", expected), self.runtime.calls)
        self.assertEqual(self.runtime.live, OLD)
        self.assertFalse(self.runtime.state.exists())
        self.assertFalse(self.runtime.pending.exists())

    def test_unchanged_no_pull_or_restart(self):
        self.deploy()
        self.runtime.calls.clear()
        self.assertEqual(self.deploy()["outcome"], "no_change")
        self.assertTrue(all(c[0] == "smoke" for c in self.runtime.calls))

    def test_frontend_only(self):
        self.deploy()
        self.runtime.calls.clear()
        next_release = manifest()
        next_release["images"]["frontend"]["input_sha256"] = "e" * 64
        next_release["images"]["frontend"]["config_digest"] = "sha256:" + "f" * 64
        self.assertEqual(self.deploy(next_release)["changed"], ["frontend"])
        self.assertIn(("apply", ("frontend",)), self.runtime.calls)
        self.assertNotIn(("pull", "api"), self.runtime.calls)
        self.assertEqual(self.runtime.live["api"], NEW["api"])

    def test_stale_snapshot_rejected_before_pull(self):
        with self.assertRaisesRegex(ds.ReleaseError, "changed since authorization"):
            self.runtime.deploy(manifest(), "0" * 64)
        self.assertEqual(self.runtime.calls, [])

    def test_failed_pull_no_mutation(self):
        self.runtime.fail_pull = True
        with self.assertRaisesRegex(ds.ReleaseError, "invalid digest"):
            self.deploy()
        self.assertFalse(self.runtime.pending.exists())
        self.assertEqual(self.runtime.live, OLD)

    def test_config_drift_during_pull_blocks_restart(self):
        self.runtime.drift_pull = True
        with self.assertRaisesRegex(ds.ReleaseError, "changed during image pulls"):
            self.deploy()
        self.assertFalse(self.runtime.pending.exists())
        self.assertEqual(self.runtime.live, OLD)

    def test_smoke_failure_restores_previous_image_ids(self):
        self.runtime.fail_candidate = True
        self.assertEqual(self.deploy()["outcome"], "rolled_back")
        self.assertEqual(self.runtime.live, OLD)
        self.assertFalse(self.runtime.state.exists())
        self.assertFalse(self.runtime.pending.exists())

    def test_authorized_rollback_exercise(self):
        self.assertEqual(self.deploy(exercise=True)["outcome"], "rolled_back")
        self.assertIn(("smoke", NEW), self.runtime.calls)
        self.assertEqual(self.runtime.live, OLD)

    def test_rollback_restores_previous_saved_state(self):
        self.deploy()
        previous = ds.read_json(self.runtime.state)
        candidate = manifest()
        candidate["images"]["frontend"]["input_sha256"] = "e" * 64
        candidate["images"]["frontend"]["config_digest"] = "sha256:" + "f" * 64
        self.assertEqual(self.deploy(candidate, exercise=True)["outcome"], "rolled_back")
        self.assertEqual(ds.read_json(self.runtime.state), previous)
        self.assertEqual(self.runtime.live, NEW)

    def test_failed_rollback_retains_journal_and_explicit_recovery(self):
        self.runtime.fail_candidate = self.runtime.fail_rollback = True
        self.assertEqual(self.deploy()["outcome"], "rollback_failed")
        self.assertTrue(self.runtime.pending.exists())
        with self.assertRaisesRegex(ds.ReleaseError, "Unresolved deployment journal"):
            self.runtime.snapshot()
        self.runtime.fail_rollback = False
        with self.assertRaisesRegex(ds.ReleaseError, "original authorized commit"):
            self.runtime.recover("d" * 40)
        self.assertEqual(self.runtime.recover(COMMIT)["outcome"], "rolled_back")
        self.assertEqual(self.runtime.live, OLD)
        self.assertFalse(self.runtime.pending.exists())

    def test_live_drift_blocks_release(self):
        self.deploy()
        self.runtime.live["api"] = OLD["api"]
        with self.assertRaisesRegex(ds.ReleaseError, "Live image drift"):
            self.runtime.snapshot()

    def test_independent_activation_not_reverted(self):
        self.runtime.advance_activation = True
        self.assertTrue(self.deploy()["cache_activation_changed"])
        self.assertEqual(self.runtime.activation, "a2")

    def test_lock_excludes_second_deployer(self):
        with self.runtime.lock():
            with self.assertRaisesRegex(ds.ReleaseError, "Another serving deployment"):
                with self.runtime.lock():
                    self.fail("overlapping deploy lock")


class ManifestTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(ds.validate_manifest(manifest())["commit"], COMMIT)

    def test_obsolete_manifest_rejected(self):
        value = manifest()
        value["schema_version"] = 1
        with self.assertRaisesRegex(ds.ReleaseError, "Unsupported release manifest"):
            ds.validate_manifest(value)

    def test_unverified_config_digest_rejected(self):
        value = manifest()
        del value["images"]["api"]["config_digest"]
        with self.assertRaises(ds.ReleaseError):
            ds.validate_manifest(value)

    def test_mutable_tag_rejected(self):
        v = manifest()
        v["images"]["api"]["ref"] = ds.REGISTRY + "api:latest"
        with self.assertRaises(ds.ReleaseError):
            ds.validate_manifest(v)

    def test_wrong_repository_rejected(self):
        v = manifest()
        v["repository"] = "another/repo"
        with self.assertRaises(ds.ReleaseError):
            ds.validate_manifest(v)

    def test_release_tag_mismatch_rejected(self):
        v = manifest()
        v["tag"] = TAG.replace(COMMIT[:12], "f" * 12)
        with self.assertRaises(ds.ReleaseError):
            ds.validate_manifest(v)

    def test_copy_source_contract(self):
        self.assertEqual(cli.copy_sources("FROM python:3.11\nCOPY a.py \\\n b.py /app/"), ["a.py", "b.py"])
        for directive in ("COPY . /app", "COPY --from=build /x /y", "ADD foo /bar", "COPY ../secret /app"):
            with self.subTest(directive=directive), self.assertRaises(ds.ReleaseError):
                cli.copy_sources(directive)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / cli.PREFIX
        self.project.mkdir(parents=True)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "test")
        self.write("airflow_pipeline/Dockerfile.serving", "FROM base\nCOPY scripts/serving_*.py /app/\n")
        for name in ("serving_http", "serving_api", "serving_mobility", "serving_operations", "serving_operations_history", "serving_cache"):
            self.write(f"airflow_pipeline/scripts/{name}.py", "pass\n")
        self.write("streamlit_app/v2/Dockerfile", "FROM base\nCOPY app.py /app/\n")
        self.write("streamlit_app/v2/app.py", "pass\n")
        self.write("docker-compose.serving.yaml", "services: {}\n")
        self.base = self.commit()
        self.mock_project = patch.object(cli, "PROJECT", self.project)
        self.mock_project.start()
        self.addCleanup(self.mock_project.stop)

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def write(self, name, content):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "test")
        return self.git("rev-parse", "HEAD")

    def test_fingerprints_are_commit_scoped_and_component_specific(self):
        baseline = cli.fingerprints(self.base)
        self.write("streamlit_app/v2/app.py", "print(1)\n")
        self.assertEqual(cli.fingerprints(self.base), baseline)
        frontend = cli.fingerprints(self.commit())
        self.assertEqual(frontend["api"], baseline["api"])
        self.assertNotEqual(frontend["frontend"], baseline["frontend"])
        self.write("airflow_pipeline/scripts/serving_cache.py", "print(2)\n")
        api = cli.fingerprints(self.commit())
        self.assertNotEqual(api["api"], frontend["api"])
        self.assertEqual(api["frontend"], frontend["frontend"])
        self.write("airflow_pipeline/scripts/serving_http.py", "print(3)\n")
        shared = cli.fingerprints(self.commit())
        self.assertTrue(all(shared[k] != api[k] for k in ds.SERVICES))
        self.write("airflow_pipeline/tests/test_whatever.py", "pass\n")
        self.write("README.md", "docs\n")
        self.assertEqual(cli.fingerprints(self.commit()), shared)

    def test_missing_copy_source_rejected(self):
        self.write("streamlit_app/v2/Dockerfile", "FROM base\nCOPY missing /app/\n")
        with self.assertRaisesRegex(ds.ReleaseError, "COPY input not tracked"):
            cli.fingerprints(self.commit())


class CliTests(unittest.TestCase):
    def test_latest_branch_ci_must_pass(self):
        older = {"head_sha": COMMIT, "head_branch": "feature/nyc-v2", "id": 1,
                 "event": "push", "status": "completed", "conclusion": "success"}
        failed = {**older, "id": 2, "conclusion": "failure"}
        with patch.object(cli, "runs", return_value=[older, failed]):
            with self.assertRaisesRegex(ds.ReleaseError, "not green"):
                cli.verify_ci(COMMIT)
        with patch.object(cli, "runs", return_value=[older, {**failed, "head_branch": TAG}]):
            self.assertEqual(cli.verify_ci(COMMIT), 1)

    def test_no_creates_no_release_tag_no_deployment(self):
        snapshot = {"live": OLD, "state": None, "config_sha256": CONFIG}
        with patch.object(cli, "target", return_value=(COMMIT, "feature/nyc-v2")), \
                patch.object(cli, "verify_ci", return_value=33), \
                patch.object(cli, "fingerprints", return_value=INPUTS), \
                patch.object(cli, "compose_hash", return_value=COMPOSE), \
                patch.object(cli, "remote", return_value=snapshot) as remote, \
                patch.object(cli, "git") as git, patch.object(cli, "deployment_status") as status, \
                patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="no"), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.release({})
        git.assert_not_called()
        status.assert_not_called()
        self.assertEqual(remote.call_count, 1)
        self.assertEqual(remote.call_args.args[1], "status")

    def test_yes_has_one_prompt_and_reports_real_result(self):
        snapshot = {"live": OLD, "state": None, "config_sha256": CONFIG}
        with patch.object(cli, "target", return_value=(COMMIT, "feature/nyc-v2")), \
                patch.object(cli, "verify_ci", return_value=33), \
                patch.object(cli, "fingerprints", return_value=INPUTS), \
                patch.object(cli, "compose_hash", return_value=COMPOSE), \
                patch.object(cli, "remote", side_effect=[snapshot, {"outcome": "success"}]) as remote, \
                patch.object(cli, "git") as git, patch.object(cli, "find_manifest", return_value=manifest()), \
                patch.object(cli, "deployment_status") as status, patch.object(cli.secrets, "token_hex", return_value="b" * 12), \
                patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="yes") as prompt, \
                contextlib.redirect_stdout(io.StringIO()):
            cli.release({})
        prompt.assert_called_once()
        self.assertEqual(git.call_args_list, [call("tag", TAG, COMMIT), call("push", "origin", f"refs/tags/{TAG}")])
        self.assertEqual(remote.call_args.args[2]["expected_snapshot"], ds.digest(snapshot))
        self.assertEqual([x.args[1] for x in status.call_args_list], ["in_progress", "success"])

    def test_action_job_fails_on_verified_rollback(self):
        record = {"sha": COMMIT, "environment": cli.ENVIRONMENT,
                  "payload": json.dumps({"tag": TAG, "run_id": 11, "run_attempt": 1})}
        with patch.object(cli, "release_identity", return_value=(COMMIT, TAG, 11, 1)), \
                patch.object(cli, "api", side_effect=[record, [{"id": 1, "state": "failure"}]]), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ds.ReleaseError, "did not succeed"):
                cli.wait_for_operator(22)


if __name__ == "__main__":
    unittest.main()
