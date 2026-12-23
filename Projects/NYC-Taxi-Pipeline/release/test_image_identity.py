"""Portable image identity contract tests; no Docker daemon or registry required."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, call

import deploy_serving as ds
import release_cli as cli

# Observed values from the failed real deployment, not an arbitrary store ID.
COMMIT = "8ee8e60467a73a16a421eafed1c5416271ed87a5"
CONFIG = "sha256:db6e0fa23b218ff260e17bc7b3d96e6787ff3cb99f1665433a61d3a18bf0eb4f"
MANIFEST = "sha256:754360c835c375f7c53021680c72db33953abd33f561e7fa0679af2de2faaf6a"
ENTRY = {
    "input_sha256": "a" * 64,
    "ci_image_id": CONFIG,
    "config_digest": CONFIG,
    "ref": ds.REGISTRY + "api@" + MANIFEST,
}
IMAGE_MEDIA = "application/vnd.docker.distribution.manifest.v2+json"
CONFIG_MEDIA = "application/vnd.docker.container.image.v1+json"


def inspect_item(containerd):
    value = {
        "Id": MANIFEST if containerd else CONFIG,
        "RepoDigests": [ENTRY["ref"]],
        "Os": "linux",
        "Architecture": "amd64",
        "Config": {"Labels": {"org.opencontainers.image.revision": COMMIT}},
    }
    if containerd:
        value["Descriptor"] = {"digest": MANIFEST, "mediaType": IMAGE_MEDIA, "size": 2199}
    return value


class ImageIdentityTests(unittest.TestCase):
    def test_classic_store_config_id(self):
        self.assertEqual(ds.verify_pulled_image("api", ENTRY, inspect_item(False), COMMIT), CONFIG)

    def test_containerd_store_manifest_id(self):
        self.assertEqual(ds.verify_pulled_image("api", ENTRY, inspect_item(True), COMMIT), MANIFEST)

    def test_ci_store_identity_not_assumed_portable(self):
        entry = dict(ENTRY, ci_image_id="sha256:" + "f" * 64)
        self.assertEqual(ds.verify_pulled_image("api", entry, inspect_item(True), COMMIT), MANIFEST)

    def test_unrelated_local_id_rejected(self):
        item = inspect_item(True)
        item["Id"] = "sha256:" + "f" * 64
        with self.assertRaisesRegex(ds.ReleaseError, "local image ID mismatch"):
            ds.verify_pulled_image("api", ENTRY, item, COMMIT)

    def test_wrong_registry_digest_rejected_even_with_correct_id(self):
        item = inspect_item(True)
        item["RepoDigests"] = [ds.REGISTRY + "api@sha256:" + "e" * 64]
        with self.assertRaisesRegex(ds.ReleaseError, "registry digest mismatch"):
            ds.verify_pulled_image("api", ENTRY, item, COMMIT)

    def test_wrong_revision_rejected(self):
        item = inspect_item(True)
        item["Config"]["Labels"]["org.opencontainers.image.revision"] = "a" * 40
        with self.assertRaisesRegex(ds.ReleaseError, "revision mismatch"):
            ds.verify_pulled_image("api", ENTRY, item, COMMIT)

    def test_wrong_platform_rejected(self):
        item = inspect_item(True)
        item["Architecture"] = "arm64"
        with self.assertRaisesRegex(ds.ReleaseError, "platform mismatch"):
            ds.verify_pulled_image("api", ENTRY, item, COMMIT)

    def test_wrong_or_missing_descriptor_rejected(self):
        for descriptor in (None, {"digest": CONFIG, "mediaType": IMAGE_MEDIA},
                           {"digest": MANIFEST, "mediaType": "application/vnd.oci.image.index.v1+json"}):
            with self.subTest(descriptor=descriptor):
                item = inspect_item(True)
                item["Descriptor"] = descriptor
                with self.assertRaisesRegex(ds.ReleaseError, "descriptor mismatch"):
                    ds.verify_pulled_image("api", ENTRY, item, COMMIT)

    def test_pull_returns_verified_runtime_id(self):
        with patch.object(ds, "run", side_effect=["", json.dumps([inspect_item(True)])]) as run:
            self.assertEqual(ds.Runtime.pull(None, "api", ENTRY, COMMIT), MANIFEST)
        self.assertEqual(run.call_args_list, [
            call(["docker", "pull", "--platform", ds.PLATFORM, ENTRY["ref"]], timeout=300),
            call(["docker", "image", "inspect", ENTRY["ref"]]),
        ])


class PublishingIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "image.tar.gz"
        self.local = "nyc-ci-api:" + COMMIT

    def write_archive(self, *, arch="amd64", revision=COMMIT, tag=None, config_path="blobs/sha256/config"):
        config = json.dumps({
            "os": "linux", "architecture": arch,
            "config": {"Labels": {"org.opencontainers.image.revision": revision}},
            "rootfs": {"type": "layers", "diff_ids": ["sha256:" + "f" * 64]},
        }, indent=2).encode()
        manifest = [{"RepoTags": [tag or self.local], "Config": config_path, "Layers": []}]
        with tarfile.open(self.path, "w:gz") as tar:
            for name, data in [("manifest.json", json.dumps(manifest).encode()), (config_path, config)]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return "sha256:" + hashlib.sha256(config).hexdigest()

    def test_exact_archive_config_hash_classic_and_oci_layout(self):
        for path in ("config.json", "blobs/sha256/config"):
            with self.subTest(path=path):
                expected = self.write_archive(config_path=path)
                self.assertEqual(cli.archive_config_digest(self.path, self.local, COMMIT), expected)

    def test_archive_wrong_tag_platform_revision_rejected(self):
        for args in ({"tag": "other:latest"}, {"arch": "arm64"}, {"revision": "b" * 40}):
            with self.subTest(args=args):
                self.write_archive(**args)
                with self.assertRaises(ds.ReleaseError):
                    cli.archive_config_digest(self.path, self.local, COMMIT)

    def test_registry_inspects_immutable_ref_and_matches_config(self):
        value = {"schemaVersion": 2, "mediaType": IMAGE_MEDIA,
                 "config": {"mediaType": CONFIG_MEDIA, "digest": CONFIG}}
        with patch.object(cli, "command", return_value=json.dumps(value)) as command:
            cli.verify_registry_config(ENTRY["ref"], CONFIG)
        command.assert_called_once_with(["docker", "buildx", "imagetools", "inspect", "--raw", ENTRY["ref"]])

    def test_registry_rejects_mismatched_config(self):
        value = {"schemaVersion": 2, "mediaType": IMAGE_MEDIA,
                 "config": {"mediaType": CONFIG_MEDIA, "digest": MANIFEST}}
        with patch.object(cli, "command", return_value=json.dumps(value)):
            with self.assertRaisesRegex(ds.ReleaseError, "differs from tested image"):
                cli.verify_registry_config(ENTRY["ref"], CONFIG)

    def test_registry_rejects_index_without_platform_selection(self):
        value = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json"}
        with patch.object(cli, "command", return_value=json.dumps(value)):
            with self.assertRaisesRegex(ds.ReleaseError, "single|one published platform"):
                cli.verify_registry_config(ENTRY["ref"], CONFIG)


class PublishFlowTests(unittest.TestCase):
    def run_publish(self, mismatch=False):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder)
            for service in ds.SERVICES:
                (root / f"{service}.tar.gz").touch()
            output = root / "github-output"
            result = root / "manifest.json"
            stack.enter_context(patch.dict(os.environ, {"GITHUB_ACTOR": "owner",
                                                       "GH_TOKEN": "mock-token",
                                                       "GITHUB_OUTPUT": str(output)}))
            tag = f"nyc-v2-deploy-{COMMIT[:12]}-{'a' * 12}"
            stack.enter_context(patch.object(cli, "release_identity", return_value=(COMMIT, tag, 1, 1)))
            stack.enter_context(patch.object(cli, "verify_ci"))
            stack.enter_context(patch.object(cli, "fingerprints",
                                             return_value={n: "a" * 64 for n in ds.SERVICES}))
            stack.enter_context(patch.object(cli, "compose_hash", return_value="b" * 64))
            stack.enter_context(patch.object(cli, "archive_config_digest", return_value=CONFIG))
            stack.enter_context(patch.object(cli.subprocess, "run",
                                             return_value=subprocess.CompletedProcess([], 0)))
            item = inspect_item(False)
            item["Id"] = "sha256:" + "f" * 64  # loaded ID is not a portable certificate
            registry = {"schemaVersion": 2, "mediaType": IMAGE_MEDIA,
                        "config": {"mediaType": CONFIG_MEDIA,
                                   "digest": MANIFEST if mismatch else CONFIG}}

            def command(args, **kwargs):
                if args[:3] == ["docker", "image", "inspect"]:
                    return json.dumps([item])
                if args[:2] == ["docker", "push"]:
                    return f"digest: {MANIFEST} size: 2199"
                if args[:4] == ["docker", "buildx", "imagetools", "inspect"]:
                    return json.dumps(registry)
                return ""

            stack.enter_context(patch.object(cli, "command", side_effect=command))
            api = stack.enter_context(patch.object(cli, "api", return_value={"sha": COMMIT, "id": 5}))
            status = stack.enter_context(patch.object(cli, "deployment_status"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if mismatch:
                with self.assertRaisesRegex(ds.ReleaseError, "differs from tested image"):
                    cli.publish(root, result)
                api.assert_not_called()
                status.assert_not_called()
                self.assertFalse(result.exists())
                self.assertFalse(output.exists())
            else:
                cli.publish(root, result)
                value = ds.validate_manifest(json.loads(result.read_text()))
                self.assertEqual(value["platform"], ds.PLATFORM)
                for name in ds.SERVICES:
                    entry = value["images"][name]
                    self.assertEqual(entry["config_digest"], CONFIG)
                    self.assertEqual(entry["ci_image_id"], item["Id"])
                    self.assertEqual(entry["ref"], ds.REGISTRY + name + "@" + MANIFEST)
                self.assertEqual(output.read_text(), "deployment_id=5\n")
                status.assert_called_once()

    def test_published_manifest_separates_ci_id_from_verified_config(self):
        self.run_publish()

    def test_registry_mismatch_blocks_deployment_record(self):
        self.run_publish(mismatch=True)


if __name__ == "__main__":
    unittest.main()
