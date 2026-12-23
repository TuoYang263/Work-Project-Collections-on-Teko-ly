"""One-confirmation controlled release; GitHub Actions publishes, operator SSH deploys."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import secrets
import shlex
import subprocess
import tarfile
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

from deploy_serving import (REGISTRY, REPOSITORY, SERVICES, SHA, TAG, ID, ReleaseError,
                            canonical, changed_services, digest, require, validate_manifest,
                            PLATFORM, MANIFEST_MEDIA_TYPES, CONFIG_MEDIA_TYPES)

PROJECT = Path(__file__).resolve().parents[1]
PREFIX = "Projects/NYC-Taxi-Pipeline/"
WORKFLOW = "nyc_v2_incident_tests.yml"
BRANCHES = {"feature/nyc-v2", "main"}
ENVIRONMENT = "nyc-v2-vps"
ACTIONS = f"https://github.com/{REPOSITORY}/actions/runs/"


def command(args, *, data=None, timeout=120):
    p = subprocess.run(args, input=data, text=True, capture_output=True, timeout=timeout, cwd=PROJECT)
    if p.returncode:
        raise ReleaseError(f"{args[0]} failed ({p.returncode}): {p.stderr[-1500:]}")
    return p.stdout.strip()


def git(*args):
    return command(["git", *args])


def api(path, payload=None):
    args = ["gh", "api", f"repos/{REPOSITORY}/{path}"]
    if payload is not None:
        args += ["--method", "POST", "--input", "-"]
    return json.loads(command(args, data=json.dumps(payload) if payload is not None else None))


def git_blob(commit, path):
    proc = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=PROJECT, capture_output=True, check=True)
    return proc.stdout


def tree_entries(commit, root):
    proc = subprocess.run(["git", "ls-tree", "--full-tree", "-r", "-z", commit, "--", root], cwd=PROJECT,
                          capture_output=True, check=True)
    result = {}
    for record in proc.stdout.split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            result[path.decode()] = meta.decode()
    return result


def copy_sources(dockerfile):
    """Existing images use plain, explicit local COPY instructions. Fail on new syntax."""
    lines = re.sub(r"\\\r?\n", " ", dockerfile).splitlines()
    sources = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        instruction, _, rest = line.partition(" ")
        if instruction.upper() == "ADD":
            raise ReleaseError("ADD requires explicit release fingerprint review")
        if instruction.upper() != "COPY":
            continue
        values = shlex.split(rest)
        require(len(values) >= 2 and not rest.lstrip().startswith(("[", "--")), "Unsupported COPY syntax")
        for value in values[:-1]:
            path = PurePosixPath(value)
            require(not path.is_absolute() and ".." not in path.parts and value not in {".", "./"}
                    and "$" not in value and "\\" not in value, "Unsafe or dynamic COPY source")
            sources.append(value.removeprefix("./"))
    require(sources, "Dockerfile has no explicit COPY sources")
    return sources


def image_inputs(commit, context, filename, shared=()):
    root = PREFIX + context
    entries = tree_entries(commit, root)
    dockerfile = root + "/" + filename
    patterns = copy_sources(git_blob(commit, dockerfile).decode())
    selected = {dockerfile: entries[dockerfile]}
    for name in (".dockerignore", filename + ".dockerignore"):
        path = root + "/" + name
        if path in entries:
            selected[path] = entries[path]
    for pattern in patterns:
        matches = {path: meta for path, meta in entries.items()
                   if fnmatch.fnmatchcase(path.removeprefix(root + "/"), pattern)
                   or path.startswith(root + "/" + pattern.rstrip("/") + "/")}
        require(matches, f"COPY input not tracked: {pattern}")
        require(all(meta.startswith(("100644 blob ", "100755 blob ")) for meta in matches.values()),
                "COPY inputs must be regular tracked files")
        selected.update(matches)
    for path in shared:
        entries = tree_entries(commit, path)
        require(path in entries, "Shared API contract missing")
        selected[path] = entries[path]
    return digest(selected)


def fingerprints(commit):
    require(SHA.fullmatch(commit), "Invalid target commit")
    shared = [PREFIX + "airflow_pipeline/scripts/" + name for name in (
        "serving_http.py", "serving_api.py", "serving_mobility.py", "serving_operations.py", "serving_operations_history.py"
    )]
    return {
        "api": image_inputs(commit, "airflow_pipeline", "Dockerfile.serving"),
        "frontend": image_inputs(commit, "streamlit_app/v2", "Dockerfile", shared),
    }


def compose_hash(commit):
    return hashlib.sha256(git_blob(commit, PREFIX + "docker-compose.serving.yaml").replace(b"\r\n", b"\n")).hexdigest()


def runs(commit):
    query = urlencode({"event": "push", "head_sha": commit, "per_page": 100})
    return api(f"actions/workflows/{WORKFLOW}/runs?{query}")["workflow_runs"]


def verify_ci(commit, branch=None):
    eligible = [r for r in runs(commit) if r["head_sha"] == commit and r["head_branch"] in BRANCHES
                and (branch is None or r["head_branch"] == branch) and r["event"] == "push"]
    require(eligible, "No branch CI for this exact commit; push and wait for CI")
    latest = max(eligible, key=lambda x: x["id"])
    require(latest["status"] == "completed" and latest["conclusion"] == "success", "Latest branch CI is not green")
    return latest["id"]


def release_identity():
    commit = os.environ["GITHUB_SHA"]
    tag = os.environ["GITHUB_REF_NAME"]
    require(os.environ["GITHUB_REF"] == f"refs/tags/{tag}", "Only an explicit release tag may publish")
    match = TAG.fullmatch(tag)
    require(SHA.fullmatch(commit) and match and match.group(1) == commit[:12], "Release tag does not match commit")
    require(os.environ["GITHUB_REPOSITORY"].casefold() == REPOSITORY.casefold(), "Wrong release repository")
    for name in ("GITHUB_ACTOR", "GITHUB_TRIGGERING_ACTOR"):
        require(os.environ[name].casefold() == REPOSITORY.split("/")[0].casefold(), "Only repository owner may authorize release")
    return commit, tag, int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])


def deployment_status(deployment_id, state, message, run_id):
    require(len(message) <= 140, "Deployment status too long")
    return api(f"deployments/{deployment_id}/statuses", {
        "state": state, "description": message, "log_url": ACTIONS + str(run_id),
        "environment": ENVIRONMENT, "auto_inactive": state == "success",
    })


def archive_config_digest(archive, local, commit):
    """Hash the original image-config bytes in the exact tested docker-save archive."""
    def read_small_file(tar, name):
        member = tar.getmember(name)
        require(member.isfile() and 0 < member.size <= 4 * 1024 * 1024,
                "Invalid tested image archive metadata")
        with tar.extractfile(member) as stream:
            return stream.read()

    with tarfile.open(archive, "r:gz") as tar:
        manifest = json.loads(read_small_file(tar, "manifest.json"))
        require(isinstance(manifest, list) and len(manifest) == 1
                and local in (manifest[0].get("RepoTags") or []),
                "Expected one tested image in archive")
        config_bytes = read_small_file(tar, manifest[0]["Config"])
    config = json.loads(config_bytes)
    require(config.get("os") == "linux" and config.get("architecture") == "amd64",
            "Tested archive platform mismatch")
    require((config["config"].get("Labels") or {}).get("org.opencontainers.image.revision") == commit,
            "Tested archive revision mismatch")
    return "sha256:" + hashlib.sha256(config_bytes).hexdigest()


def verify_registry_config(ref, expected_config):
    # Inspect the exact pushed digest, never a mutable tag. An OCI index or a
    # manifest list needs a separate multi-platform selection contract.
    manifest = json.loads(command(["docker", "buildx", "imagetools", "inspect", "--raw", ref]))
    require(manifest.get("schemaVersion") == 2 and manifest.get("mediaType") in MANIFEST_MEDIA_TYPES,
            "Expected one published platform manifest")
    config = manifest.get("config") or {}
    require(config.get("mediaType") in CONFIG_MEDIA_TYPES and config.get("digest") == expected_config,
            "Published manifest config differs from tested image archive")


def publish(artifact_dir, manifest_path):
    commit, tag, run_id, attempt = release_identity()
    verify_ci(commit)
    inputs = fingerprints(commit)
    # The archives are exported only after each candidate's real CI tests pass.
    images = {}
    login = subprocess.run(["docker", "login", "ghcr.io", "-u", os.environ["GITHUB_ACTOR"], "--password-stdin"],
                           input=os.environ["GH_TOKEN"], text=True, capture_output=True)
    require(login.returncode == 0, "GHCR authentication failed")
    try:
        for name in SERVICES:
            archive = Path(artifact_dir) / f"{name}.tar.gz"
            require(archive.is_file(), f"Missing tested {name} image archive")
            local = f"nyc-ci-{name}:{commit}"
            config_digest = archive_config_digest(archive, local, commit)
            command(["docker", "load", "--input", str(archive)], timeout=300)
            item = json.loads(command(["docker", "image", "inspect", local]))[0]
            require(ID.fullmatch(item["Id"]) and (item["Config"].get("Labels") or {}).get("org.opencontainers.image.revision") == commit,
                    "Tested image revision mismatch")
            require(item.get("Os") == "linux" and item.get("Architecture") == "amd64",
                    "Loaded tested image platform mismatch")
            version = f"{REGISTRY}{name}:sha-{commit}-{run_id}-{attempt}"
            command(["docker", "tag", local, version])
            pushed = command(["docker", "push", version], timeout=600)
            matches = re.findall(r"digest: (sha256:[0-9a-f]{64})\b", pushed)
            require(len(set(matches)) == 1, "Registry did not return a unique manifest digest")
            ref = f"{REGISTRY}{name}@{matches[-1]}"
            verify_registry_config(ref, config_digest)
            images[name] = {"input_sha256": inputs[name], "ci_image_id": item["Id"],
                            "config_digest": config_digest, "ref": ref}
            print(f"Published tested {name}: {ref}; verified config {config_digest}", flush=True)
    finally:
        subprocess.run(["docker", "logout", "ghcr.io"], text=True, capture_output=True)
    record = api("deployments", {"ref": commit, "task": "deploy:nyc-v2-serving", "auto_merge": False,
               "required_contexts": [], "environment": ENVIRONMENT, "production_environment": True,
               "description": "Owner-authorized serving release; existing operator SSH transport",
               "payload": {"tag": tag, "run_id": run_id, "run_attempt": attempt}})
    deployment_id = record["id"]
    require(record["sha"] == commit and type(deployment_id) is int, "Deployment record mismatch")
    manifest = validate_manifest({"schema_version": 2, "platform": PLATFORM, "repository": REPOSITORY, "commit": commit,
        "tag": tag, "run_id": run_id, "run_attempt": attempt, "deployment_id": deployment_id,
        "compose_sha256": compose_hash(commit), "images": images})
    deployment_status(deployment_id, "pending", "Tested images published; awaiting authorized operator deployment", run_id)
    Path(manifest_path).write_bytes(canonical(manifest) + b"\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"deployment_id={deployment_id}\n")


def deployment_payload(record):
    value = record.get("payload")
    return json.loads(value) if isinstance(value, str) else value


def wait_for_operator(deployment_id):
    commit, tag, run_id, attempt = release_identity()
    record = api(f"deployments/{deployment_id}")
    require(record["sha"] == commit and record.get("environment") == ENVIRONMENT
            and deployment_payload(record) == {"tag": tag, "run_id": run_id, "run_attempt": attempt}, "Wrong deployment record")
    seen = set()
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        statuses = api(f"deployments/{deployment_id}/statuses?per_page=100")
        for item in reversed(statuses):
            if item["id"] not in seen:
                seen.add(item["id"])
                description = (item.get("description") or "").replace("\n", " ").replace("\r", " ")
                print(f"Operator deployment: {item['state']} - {description}", flush=True)
        if statuses and statuses[0]["state"] in {"success", "failure", "error", "inactive"}:
            require(statuses[0]["state"] == "success", "VPS release did not succeed; inspect operator evidence")
            return
        time.sleep(8)
    raise ReleaseError("No verified operator result within 30 minutes; actual VPS state must be reconciled")


def gateway_fingerprint():
    files = ("deploy_serving.py", "vps_gateway.py")
    return digest({name: hashlib.sha256((PROJECT / "release" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for name in files})


def load_config(path):
    config = json.loads(Path(path).expanduser().read_text())
    require(set(config) == {"ssh_host"}, "Local release config must contain only ssh_host")
    require(re.fullmatch(r"(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*", config.get("ssh_host", "")), "Use an existing SSH host alias")
    return config


def remote(config, action, request, timeout=1350):
    # The privileged endpoint is installed once by the VPS administrator.
    # No operator-controlled paths, commands or Python source cross this boundary.
    payload = {**request, "action": action, "gateway_sha256": gateway_fingerprint()}
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15", "--",
           config["ssh_host"], "sudo -n /usr/local/libexec/nyc-v2-serving-release/vps_gateway.py"]
    p = subprocess.run(cmd, input=json.dumps(payload),
                       text=True, stdout=subprocess.PIPE, timeout=timeout)
    try:
        result = json.loads(p.stdout)
    except (ValueError, TypeError) as exc:
        raise ReleaseError("No verified VPS response; inspect actual state before retrying") from exc
    require(isinstance(result, dict), "Invalid VPS response")
    if action != "deploy":
        require(p.returncode == 0, "VPS operation did not succeed")
    return result


def target():
    branch = git("branch", "--show-current")
    require(branch in BRANCHES, "Release only feature/nyc-v2 or main")
    commit = git("rev-parse", "HEAD")
    require(SHA.fullmatch(commit), "Invalid HEAD")
    require(not git("status", "--porcelain", "--untracked-files=no", "--", ".", "../../.github/workflows/" + WORKFLOW),
            "Commit tracked NYC changes first")
    origin = git("remote", "get-url", "origin")
    normalized = origin.rstrip("/").removesuffix(".git").casefold()
    require(normalized in {f"https://github.com/{REPOSITORY}".casefold(), f"git@github.com:{REPOSITORY}".casefold(),
                           f"ssh://git@github.com/{REPOSITORY}".casefold()}, "Unexpected origin repository")
    ref = git("ls-remote", "origin", f"refs/heads/{branch}").split()
    require(len(ref) == 2 and ref[0] == commit, "Push this commit to origin before release")
    return commit, branch


def find_manifest(commit, tag):
    deadline = time.monotonic() + 900
    run_id = None
    while time.monotonic() < deadline:
        candidates = [r for r in runs(commit) if r["head_sha"] == commit and r["event"] == "push"
                      and (r.get("display_title") == f"NYC V2 release {tag}" or r.get("head_branch") == tag)]
        if candidates:
            run = max(candidates, key=lambda r: r["id"])
            if run_id is None:
                run_id = run["id"]
                print("GitHub Actions:", ACTIONS + str(run_id), flush=True)
            require(run["id"] == run_id, "Unexpected duplicate release run")
            if run["status"] == "completed" and run["conclusion"] != "success":
                raise ReleaseError("Release workflow failed before deployment")
            name = f"nyc-v2-release-manifest-{run['run_attempt']}"
            artifacts = api(f"actions/runs/{run_id}/artifacts?per_page=100")["artifacts"]
            matching = [a for a in artifacts if a["name"] == name and not a["expired"]]
            require(len(matching) <= 1, "Duplicate release manifest")
            if matching:
                with tempfile.TemporaryDirectory() as folder:
                    command(["gh", "run", "download", str(run_id), "--repo", REPOSITORY, "--name", name, "--dir", folder])
                    value = validate_manifest(json.loads((Path(folder) / "release-manifest.json").read_text()))
                require(value["commit"] == commit and value["tag"] == tag and value["run_id"] == run_id
                        and value["run_attempt"] == run["run_attempt"], "Artifact identity mismatch")
                record = api(f"deployments/{value['deployment_id']}")
                require(record["sha"] == commit and record["environment"] == ENVIRONMENT and deployment_payload(record) == {
                    "tag": tag, "run_id": run_id, "run_attempt": value["run_attempt"]}, "Deployment record mismatch")
                statuses = api(f"deployments/{value['deployment_id']}/statuses")
                require(statuses and statuses[0]["state"] == "pending", "Release no longer pending; reconcile instead")
                return value
        time.sleep(8)
    raise ReleaseError("Timed out waiting for tested image manifest; no VPS update requested")


def release(config, exercise=False):
    commit, branch = target()
    ci_id = verify_ci(commit, branch)
    inputs, compose = fingerprints(commit), compose_hash(commit)
    snapshot = remote(config, "status", {"compose_sha256": compose}, timeout=90)
    selected = changed_services(snapshot["state"], inputs)
    print(f"Green branch CI: {ACTIONS}{ci_id}\nTarget: {commit}")
    for service in SERVICES:
        print(f"{service}: {'UPDATE' if service in selected else 'UNCHANGED'}")
    print("Airflow scheduling, data/cache writes, Terraform: UNCHANGED (independent lifecycle)")
    if not selected:
        print("No serving image changes since verified VPS deployment; skipped.")
        return
    if exercise:
        print("ROLLBACK EXERCISE: deliberately fail after candidate smoke and restore the old images.")
    require(sys.stdin.isatty(), "Interactive owner authorization required")
    if input("Deploy this verified release? [y/N] ").strip().casefold() not in {"y", "yes"}:
        print("Skipped: no release tag, registry publish or deployment.")
        return
    tag = f"nyc-v2-deploy-{commit[:12]}-{secrets.token_hex(6)}"
    git("tag", tag, commit)
    git("push", "origin", f"refs/tags/{tag}")
    print(f"Authorized release tag: {tag}. Waiting for tested images ...", flush=True)
    manifest = find_manifest(commit, tag)
    require(manifest["compose_sha256"] == compose and all(manifest["images"][n]["input_sha256"] == inputs[n] for n in SERVICES),
            "Published image inputs do not match approved commit")
    deployment_id, run_id = manifest["deployment_id"], manifest["run_id"]
    deployment_status(deployment_id, "in_progress", "Operator SSH: pulling selected digests, deploying and verifying health", run_id)
    try:
        result = remote(config, "deploy", {"compose_sha256": compose, "manifest": manifest,
                                            "expected_snapshot": digest(snapshot), "exercise": exercise})
    except BaseException:
        deployment_status(deployment_id, "error", "VPS response not verified; reconcile actual state before retrying", run_id)
        raise
    outcome = result.get("outcome")
    messages = {"success": ("success", "Verified serving deployment and HTTP smoke"),
                "no_change": ("success", "No service changes; existing serving state verified"),
                "rolled_back": ("failure", "Candidate failed; previous image IDs and HTTP smoke verified"),
                "rollback_failed": ("error", "Rollback not verified; recovery journal retained")}
    state, message = messages.get(outcome, ("error", "Unknown VPS result; reconcile before retrying"))
    if result.get("cache_activation_changed"):
        message += "; independent cache activation observed"
    print(f"VPS result: {json.dumps(result, sort_keys=True)}", flush=True)
    try:
        deployment_status(deployment_id, state, message, run_id)
    except Exception as exc:
        raise ReleaseError(f"VPS outcome above is real; GitHub status update failed: {exc}. Do not blindly redeploy.") from exc
    print("Release workflow:", ACTIONS + str(run_id))
    require(state == "success", message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    operator = commands.add_parser("release")
    operator.add_argument("--config", default="~/.config/nyc-v2/release.json")
    operator.add_argument("--exercise-rollback", action="store_true")
    status = commands.add_parser("status", help="Read-only VPS preflight")
    status.add_argument("--config", default="~/.config/nyc-v2/release.json")
    recovery = commands.add_parser("recover")
    recovery.add_argument("--config", default="~/.config/nyc-v2/release.json")
    recovery.add_argument("--commit", required=True, help="Original authorized release commit in journal")
    commands.add_parser("authorize")
    p = commands.add_parser("publish")
    p.add_argument("artifact_dir")
    p.add_argument("manifest_path")
    w = commands.add_parser("wait")
    w.add_argument("deployment_id", type=int)
    args = parser.parse_args()
    try:
        if args.action == "release":
            release(load_config(args.config), args.exercise_rollback)
        elif args.action == "status":
            commit, branch = target()
            verify_ci(commit, branch)
            print(json.dumps(remote(load_config(args.config), "status", {"compose_sha256": compose_hash(commit)}, timeout=90), indent=2))
        elif args.action == "recover":
            require(SHA.fullmatch(args.commit), "Invalid commit")
            print(remote(load_config(args.config), "recover", {"compose_sha256": compose_hash(args.commit), "commit": args.commit}))
        elif args.action == "authorize":
            commit, tag, _, _ = release_identity()
            print(f"Owner release tag {tag}; verified prior branch CI {verify_ci(commit)}")
        elif args.action == "publish":
            publish(args.artifact_dir, args.manifest_path)
        else:
            wait_for_operator(args.deployment_id)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Release stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
