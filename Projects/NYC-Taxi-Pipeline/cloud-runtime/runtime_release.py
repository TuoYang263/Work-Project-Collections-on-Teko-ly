"""Owner-authorized runtime publication; never deploys or starts resources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "release"))
from release_cli import (archive_config_digest, command, verify_ci,
                         verify_registry_config, REPOSITORY)
from runtime_guard import check_manifest, DIGEST, REVISION
from export_release import export, PATHS
from package_watchdog import package

TAG = re.compile(r"nyc-v2-runtime-([0-9a-f]{12})-[0-9a-f]{12}")
SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
RUNTIME_REPO = "ghcr.io/" + REPOSITORY.split("/")[0].lower() + "/nyc-v2-runtime"
IMAGE_REPOS = (RUNTIME_REPO, "docker.io/library/postgres", "docker.io/library/redis")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def identity(env):
    revision = env["GITHUB_SHA"]
    tag = env["GITHUB_REF_NAME"]
    match = TAG.fullmatch(tag)
    require(REVISION.fullmatch(revision) and match and match[1] == revision[:12],
            "Explicit runtime tag must match source revision")
    require(env["GITHUB_REPOSITORY"].casefold() == REPOSITORY.casefold()
            and env["GITHUB_REF"] == "refs/tags/" + tag
            and env["GITHUB_EVENT_NAME"] == "push", "Wrong release repository or trigger")
    owner = REPOSITORY.split("/")[0].casefold()
    require(all(env[key].casefold() == owner for key in
                ("GITHUB_ACTOR", "GITHUB_TRIGGERING_ACTOR")), "Owner authorization required")
    run_id, attempt = int(env["GITHUB_RUN_ID"]), int(env["GITHUB_RUN_ATTEMPT"])
    require(run_id > 0 and attempt > 0, "Invalid release run identity")
    return revision, tag, run_id, attempt


def image_digest(output):
    matches = set(re.findall(r"digest: (sha256:[0-9a-f]{64})\b", output))
    require(len(matches) == 1, "Registry manifest digest missing or ambiguous")
    return next(iter(matches))


def dependency(repository, tag, version_command, version_pattern):
    """Select the immutable Linux amd64 child, pull and smoke that exact image."""
    raw = json.loads(command(["docker", "buildx", "imagetools", "inspect",
                              "--raw", f"{repository}:{tag}"]))
    manifests = raw.get("manifests")
    require(isinstance(manifests, list), "Expected dependency multi-platform index")
    candidates = [m["digest"] for m in manifests
                  if m.get("platform", {}).get("os") == "linux"
                  and m.get("platform", {}).get("architecture") == "amd64"]
    require(len(candidates) == 1 and SHA256.fullmatch(candidates[0]),
            "Dependency platform ambiguous")
    ref = repository + "@" + candidates[0]
    command(["docker", "pull", "--platform", "linux/amd64", ref], timeout=300)
    version = command(["docker", "run", "--rm", "--network", "none",
                       "--entrypoint", version_command, ref, "--version"])
    require(re.search(version_pattern, version), "Dependency major/minor mismatch")
    inspected = json.loads(command(["docker", "image", "inspect", ref]))[0]
    require(inspected["Os"] == "linux" and inspected["Architecture"] == "amd64",
            "Dependency platform mismatch")
    verify_registry_config(ref, inspected["Id"])
    return ref


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(repo, revision, out, images, *, tag, run_id, attempt, prior_ci, config_digest):
    require(not out.exists(), "Release bundle destination exists")
    require(len(images) == 3 and all(ref.startswith(repo + "@") and DIGEST.fullmatch(ref)
            for ref, repo in zip(images, IMAGE_REPOS)), "Unexpected immutable image identities")
    out.mkdir(mode=0o700)
    release = export(repo, revision, out / "release", images)
    package(release / "cloud-runtime", out / "watchdog.zip")
    evidence = {"schema": 1, "source_revision": revision, "tag": tag, "run_id": run_id,
                "run_attempt": attempt, "prior_branch_ci_run_id": prior_ci,
                "runtime_config_digest": config_digest,
                "manifest_sha256": sha(release / "manifest.json"),
                "watchdog_sha256": sha(out / "watchdog.zip")}
    (out / "release-evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    verify_bundle(out, revision)
    return evidence


def verify_bundle(out, revision):
    """Offline integrity verification; obtain the expected revision/digests from the trusted run."""
    require(not out.is_symlink() and not any(p.is_symlink() for p in out.rglob("*")),
            "Symlinks not allowed in runtime bundle")
    require(set(p.name for p in out.iterdir()) == {"release", "watchdog.zip", "release-evidence.json"},
            "Unexpected release bundle contents")
    release = out / "release"
    evidence = json.loads((out / "release-evidence.json").read_text())
    manifest = json.loads((release / "manifest.json").read_text())
    require(evidence["schema"] == 1 and REVISION.fullmatch(revision)
            and evidence["source_revision"] == manifest["source_revision"] == revision,
            "Release source identity mismatch")
    tag = TAG.fullmatch(evidence["tag"])
    require(tag and tag[1] == revision[:12] and SHA256.fullmatch(evidence["runtime_config_digest"])
            and all(manifest[key].startswith(repo + "@") for key, repo in zip(
                ("runtime_image", "postgres_image", "redis_image"), IMAGE_REPOS)), "Invalid runtime evidence")
    require(all(type(evidence[k]) is int and evidence[k] > 0 for k in
                ("run_id", "run_attempt", "prior_branch_ci_run_id")), "Invalid CI evidence")
    check_manifest(manifest, release)
    require(set(manifest["files"]) == set(PATHS), "Wrong release file allowlist")
    require({p.relative_to(release).as_posix() for p in release.rglob("*") if p.is_file()}
            == set(PATHS) | {"manifest.json"}, "Unexpected release files")
    require(evidence["manifest_sha256"] == sha(release / "manifest.json")
            and evidence["watchdog_sha256"] == sha(out / "watchdog.zip"), "Bundle digest mismatch")
    # Verify the exact ZIP members and contents against the verified source files.
    import zipfile
    with zipfile.ZipFile(out / "watchdog.zip") as archive:
        names = archive.namelist()
        require(sorted(names) == ["lifecycle_window.py", "watchdog.py"], "Wrong watchdog ZIP members")
        for name in names:
            require(archive.read(name) == (release / "cloud-runtime" / name).read_bytes(),
                    "Watchdog ZIP content mismatch")
    return evidence


def publish(archive, out):
    revision, tag, run_id, attempt = identity(os.environ)
    prior_ci = verify_ci(revision)
    root = Path(command(["git", "rev-parse", "--show-toplevel"]))
    require(command(["git", "rev-parse", "HEAD"]) == revision, "Checkout revision mismatch")
    require(not out.exists(), "Release output already exists")
    local = f"nyc-ci-airflow:{revision}"
    config_digest = archive_config_digest(archive, local, revision)
    command(["docker", "load", "--input", str(archive)], timeout=300)
    item = json.loads(command(["docker", "image", "inspect", local]))[0]
    require(item["Id"] == config_digest and item["Os"] == "linux" and item["Architecture"] == "amd64"
            and (item["Config"].get("Labels") or {}).get("org.opencontainers.image.revision") == revision,
            "Tested archive and loaded image differ")
    # Candidates from existing Compose versions, not authorization of a dependency upgrade.
    postgres = dependency("docker.io/library/postgres", "13", "postgres", r"\bPostgreSQL\) 13\.")
    redis = dependency("docker.io/library/redis", "7.2-bookworm", "redis-server", r"\bv=7\.2\.")
    version = f"{RUNTIME_REPO}:sha-{revision}-{run_id}-{attempt}"
    login = subprocess.run(["docker", "login", "ghcr.io", "-u", os.environ["GITHUB_ACTOR"], "--password-stdin"],
                           input=os.environ["GH_TOKEN"], text=True, capture_output=True)
    require(login.returncode == 0, "GHCR authentication failed")
    try:
        command(["docker", "tag", local, version])
        digest = image_digest(command(["docker", "push", version], timeout=600))
        ref = RUNTIME_REPO + "@" + digest
        verify_registry_config(ref, config_digest)
        evidence = bundle(root, revision, out, (ref, postgres, redis), tag=tag, run_id=run_id,
                          attempt=attempt, prior_ci=prior_ci, config_digest=config_digest)
        print(json.dumps(evidence, indent=2))
    finally:
        subprocess.run(["docker", "logout", "ghcr.io"], capture_output=True)
    print("RUNTIME_RELEASE_CANDIDATE_PUBLISHED; NO_DEPLOYMENT")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    publish_args = sub.add_parser("publish")
    publish_args.add_argument("archive", type=Path)
    publish_args.add_argument("output", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("revision")
    args = p.parse_args()
    if args.action == "publish":
        publish(args.archive, args.output)
    else:
        verify_bundle(args.bundle, args.revision)
        print("RUNTIME_BUNDLE_INTEGRITY_PASS; NOT DEPLOYMENT AUTHORIZATION")
