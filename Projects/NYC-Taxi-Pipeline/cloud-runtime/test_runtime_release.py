"""Offline publication contract and bundle tests, no network or Docker."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import runtime_release as release

REV = "a" * 40
D = "sha256:" + "b" * 64
IMAGES = (release.RUNTIME_REPO + "@" + D,
          "docker.io/library/postgres@" + D, "docker.io/library/redis@" + D)


def env(revision=REV):
    owner = release.REPOSITORY.split("/")[0]
    tag = f"nyc-v2-runtime-{revision[:12]}-123456abcdef"
    return dict(GITHUB_SHA=revision, GITHUB_REF_NAME=tag, GITHUB_REF="refs/tags/" + tag,
                GITHUB_REPOSITORY=release.REPOSITORY, GITHUB_ACTOR=owner,
                GITHUB_TRIGGERING_ACTOR=owner, GITHUB_EVENT_NAME="push",
                GITHUB_RUN_ID="12", GITHUB_RUN_ATTEMPT="1")


class IdentityTests(unittest.TestCase):
    def test_owner_runtime_tag(self):
        self.assertEqual(release.identity(env())[:2], (REV, env()["GITHUB_REF_NAME"]))

    def test_reject_ordinary_push_serving_tag_other_actor_and_rerun_actor(self):
        for key, value in (("GITHUB_REF", "refs/heads/main"),
                           ("GITHUB_REF_NAME", "nyc-v2-deploy-aaaaaaaaaaaa-123456abcdef"),
                           ("GITHUB_ACTOR", "someone"), ("GITHUB_TRIGGERING_ACTOR", "someone"),
                           ("GITHUB_EVENT_NAME", "workflow_dispatch"), ("GITHUB_SHA", "c"*40)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                release.identity(dict(env(), **{key: value}))

    def test_fail_closed_missing_digest(self):
        self.assertEqual(release.image_digest("digest: " + D), D)
        for value in ("none", "digest: " + D + "\ndigest: sha256:" + "c"*64):
            with self.assertRaises(ValueError):
                release.image_digest(value)

    def test_failed_prior_ci_blocks_all_docker_commands(self):
        with patch.dict(release.os.environ, env(), clear=True), patch.object(
            release, "verify_ci", side_effect=ValueError("not green")
        ), patch.object(release, "command") as cmd:
            with self.assertRaises(ValueError):
                release.publish(Path("unused.tar.gz"), Path("unused"))
            cmd.assert_not_called()

    def test_amd64_dependency_selection_fails_ambiguous(self):
        data = {"manifests": [{"digest": D, "platform": {"os": "linux", "architecture": "amd64"}}]*2}
        with patch.object(release, "command", return_value=json.dumps(data)) as cmd:
            with self.assertRaises(ValueError):
                release.dependency("docker.io/library/postgres", "13", "postgres", "13")
            self.assertEqual(cmd.call_count, 1)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        home = Path(self.tmp.name)
        self.repo = home / "repo"
        self.repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(self.repo), *args], text=True).strip()
        git("init", "-q")
        for name in release.PATHS:
            path = self.repo / "Projects/NYC-Taxi-Pipeline" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name + "\n")
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "test")
        self.rev = git("rev-parse", "HEAD")
        self.out = home / "bundle"
        release.bundle(self.repo, self.rev, self.out, IMAGES,
                       tag=env(self.rev)["GITHUB_REF_NAME"], run_id=12, attempt=1,
                       prior_ci=11, config_digest=D)

    def test_bundle_integrity_and_exact_source(self):
        self.assertEqual(release.verify_bundle(self.out, self.rev)["source_revision"], self.rev)
        with self.assertRaises(ValueError):
            release.verify_bundle(self.out, REV)

    def test_modified_manifest_file(self):
        (self.out / "release" / release.PATHS[0]).write_text("corrupted")
        with self.assertRaises(ValueError):
            release.verify_bundle(self.out, self.rev)

    def test_modified_watchdog_even_with_updated_outer_hash(self):
        path = self.out / "watchdog.zip"
        path.unlink()
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("watchdog.py", "wrong")
            archive.writestr("lifecycle_window.py", "wrong")
        evidence = self.out / "release-evidence.json"
        value = json.loads(evidence.read_text())
        value["watchdog_sha256"] = release.sha(path)
        evidence.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            release.verify_bundle(self.out, self.rev)

    def test_extra_file_rejected(self):
        (self.out / "release" / "unexpected.txt").write_text("extra")
        with self.assertRaises(ValueError):
            release.verify_bundle(self.out, self.rev)


if __name__ == "__main__":
    unittest.main()
