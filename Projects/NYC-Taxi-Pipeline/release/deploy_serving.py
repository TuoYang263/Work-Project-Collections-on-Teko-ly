"""VPS serving-only transaction. Loaded by the fixed privileged VPS gateway.

Never starts Airflow, writes the certified cache, or invokes AWS/Terraform.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

SERVICES = ("api", "frontend")
REPOSITORY = "TuoYang263/Work-Project-Collections-on-Teko-ly"
REGISTRY = "ghcr.io/tuoyang263/nyc-v2-serving-"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
SHA = re.compile(r"[0-9a-f]{40}\Z")
ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
TAG = re.compile(r"nyc-v2-deploy-([0-9a-f]{12})-[0-9a-f]{12}\Z")
PLATFORM = "linux/amd64"
MANIFEST_MEDIA_TYPES = {
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
}
CONFIG_MEDIA_TYPES = {
    "application/vnd.docker.container.image.v1+json",
    "application/vnd.oci.image.config.v1+json",
}


class ReleaseError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ReleaseError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def compose_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def image_ref(service, value):
    require(isinstance(value, str) and value.startswith(REGISTRY + service + "@"),
            "Unexpected registry image")
    require(ID.fullmatch(value.split("@", 1)[1]), "Image must use a digest")
    return value


def validate_manifest(manifest):
    require(manifest.get("schema_version") == 2, "Unsupported release manifest; publish a new verified release")
    require(manifest.get("platform") == PLATFORM, "Unsupported release platform")
    require(manifest.get("repository") == REPOSITORY, "Wrong repository")
    commit = manifest.get("commit", "")
    tag = TAG.fullmatch(manifest.get("tag", ""))
    require(SHA.fullmatch(commit) and tag and tag.group(1) == commit[:12], "Invalid release identity")
    for key in ("run_id", "run_attempt", "deployment_id"):
        require(type(manifest.get(key)) is int and manifest[key] > 0, f"Invalid {key}")
    require(HEX64.fullmatch(manifest.get("compose_sha256", "")), "Invalid Compose fingerprint")
    entries = manifest.get("images", {})
    require(set(entries) == set(SERVICES), "Manifest must contain both tested images")
    for name in SERVICES:
        entry = entries[name]
        require(HEX64.fullmatch(entry.get("input_sha256", "")), "Invalid image input fingerprint")
        require(set(entry) == {"input_sha256", "ci_image_id", "config_digest", "ref"},
                "Invalid release image identity fields")
        require(ID.fullmatch(entry.get("ci_image_id", "")), "Invalid CI image ID")
        require(ID.fullmatch(entry.get("config_digest", "")), "Invalid image config digest")
        image_ref(name, entry.get("ref"))
    return manifest


def verify_pulled_image(name, entry, item, commit):
    """Registry digest identifies the artifact; daemon ID identifies a local image.

    Classic stores expose the config digest as Id. Containerd stores can expose
    the manifest digest instead. Only the two certified identities are allowed.
    """
    ref = image_ref(name, entry["ref"])
    manifest_digest = ref.split("@", 1)[1]
    require(ref in (item.get("RepoDigests") or []), "Pulled registry digest mismatch")
    require(item.get("Os") == "linux" and item.get("Architecture") == "amd64",
            "Pulled image platform mismatch")
    require((item["Config"].get("Labels") or {}).get("org.opencontainers.image.revision") == commit,
            "Pulled image revision mismatch")
    identity = item.get("Id")
    require(identity in {entry["config_digest"], manifest_digest},
            f"Pulled local image ID mismatch for {name}: {identity}")
    descriptor = item.get("Descriptor")
    if descriptor is not None or identity != entry["config_digest"]:
        require(isinstance(descriptor, dict) and descriptor.get("digest") == manifest_digest
                and descriptor.get("mediaType") in MANIFEST_MEDIA_TYPES,
                "Pulled image manifest descriptor mismatch")
    return identity


def read_json(path):
    return json.loads(Path(path).read_text())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".release-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def remove_file(path):
    Path(path).unlink(missing_ok=True)
    sync_dir(Path(path).parent)


def run(command, *, timeout=180):
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        # Detailed output remains on the operator's terminal, not in public Actions logs.
        raise ReleaseError(f"Command failed ({result.returncode}): {command[0]} {command[1]}\n{result.stderr[-2000:]}")
    return result.stdout.strip()


def validate_state(state, live):
    if state is None:
        return
    require(state.get("schema_version") == 1 and set(state.get("images", {})) == set(SERVICES),
            "Invalid saved deployment state")
    for name in SERVICES:
        entry = state["images"][name]
        require(HEX64.fullmatch(entry.get("input_sha256", "")), "Invalid saved fingerprint")
        require(ID.fullmatch(entry.get("image_id", "")), "Invalid saved image identity")
        image_ref(name, entry.get("ref"))
        require(entry["image_id"] == live[name], "Live image drift; reconcile before deploying")


def changed_services(state, fingerprints):
    require(set(fingerprints) == set(SERVICES), "Missing component fingerprint")
    return [name for name in SERVICES if state is None or
            state["images"][name]["input_sha256"] != fingerprints[name]]


class Runtime:
    def __init__(self, config, expected_compose):
        self.config = config
        self.project = Path(config["project_dir"])
        self.base = self.project / "docker-compose.serving.yaml"
        self.env = Path(config["env_file"])
        self.directory = Path(config["state_dir"])
        self.state = self.directory / "deployed.json"
        self.pending = self.directory / "pending.json"
        self.project_name = config["project_name"]
        require(all(p.is_absolute() for p in (self.project, self.env, self.directory)), "Absolute VPS paths required")
        require(self.project_name == "nyc-v2-serving", "Only the existing serving project is supported")
        require(self.base.is_file() and self.env.is_file(), "Existing Compose and environment file required")
        require(not self.directory.is_symlink(), "Unsafe deployment state directory")
        require(HEX64.fullmatch(expected_compose) and compose_digest(self.base) == expected_compose,
                "VPS serving Compose differs from verified release; review configuration separately")
        self.expected_compose = expected_compose
        public = config.get("public_url", "")
        require(not public or re.fullmatch(r"https://[A-Za-z0-9.:-]+/?", public), "Invalid public HTTPS URL")
        self.public = public.rstrip("/")

    def compose(self, *args, override=None, timeout=180):
        command = ["docker", "compose", "-p", self.project_name, "--project-directory", str(self.project),
                   "--env-file", str(self.env), "-f", str(self.base)]
        if override is not None:
            command.extend(("-f", str(override)))
        return run(command + list(args), timeout=timeout)

    def contract(self):
        value = json.loads(self.compose("config", "--format", "json"))
        self.config_sha256 = digest(value)
        services = value["services"]
        require(set(services) == set(SERVICES), "Unexpected services in serving Compose")
        api, frontend = services["api"], services["frontend"]
        require(api.get("read_only") and frontend.get("read_only") and not api.get("ports"), "Serving security contract changed")
        mounts = {m["target"]: m for m in api.get("volumes", [])}
        require(set(mounts) == {"/data/cache", "/data/operations_history.json"}, "Unexpected API mounts")
        for mount in mounts.values():
            require(mount.get("type") == "bind" and mount.get("read_only") is True,
                    "Certified data mounts must remain read-only")
        ports = frontend.get("ports", [])
        require(len(ports) == 1 and str(ports[0].get("published")) == "8502"
                and ports[0].get("target") == 8501 and ports[0].get("host_ip") == "127.0.0.1", "Frontend must stay on loopback")
        self.cache = Path(mounts["/data/cache"]["source"])
        self.mounts = mounts
        self.services = services
        # The deployment journal must never sit inside certified data storage.
        require(not self.directory.resolve().is_relative_to(self.cache.resolve()),
                "Deployment state must be separate from certified cache")
        require(self.cache.is_absolute() and (self.cache / "active.json").is_file(), "Missing certified cache pointer")

    def inspect_pair(self):
        result = {}
        for name in SERVICES:
            identifiers = run(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={self.project_name}",
                               "--filter", f"label=com.docker.compose.service={name}"]).splitlines()
            require(len(identifiers) == 1, f"Expected exactly one running {name} container")
            item = json.loads(run(["docker", "inspect", identifiers[0]]))[0]
            require(item["State"]["Running"] and ID.fullmatch(item["Image"]), f"Invalid running {name} image")
            require(item["HostConfig"].get("ReadonlyRootfs") is True, "Running service is not read-only")
            expected_env = self.services[name].get("environment", {})
            actual_env = dict(value.split("=", 1) for value in item["Config"]["Env"] if "=" in value)
            require(all(actual_env.get(k) == v for k, v in expected_env.items()), "Running service environment differs from Compose")
            if self.services[name].get("user"):
                require(item["Config"]["User"] == self.services[name]["user"], "Running service user differs from Compose")
            if name == "api":
                require(not item["HostConfig"].get("PortBindings"), "API must not publish host ports")
                live_mounts = {m["Destination"]: m for m in item["Mounts"]}
                for target, mount in self.mounts.items():
                    actual = live_mounts.get(target, {})
                    require(actual.get("Source") == mount["source"] and actual.get("RW") is False,
                            "Running API mount differs from configured read-only cache")
            else:
                ports = item["HostConfig"].get("PortBindings") or {}
                require(set(ports) == {"8501/tcp"} and ports["8501/tcp"] == [{"HostIp": "127.0.0.1", "HostPort": "8502"}],
                        "Running frontend port differs from loopback contract")
            result[name] = item
        return result

    def live_ids(self):
        return {name: item["Image"] for name, item in self.inspect_pair().items()}

    def pointer(self):
        return json.loads((self.cache / "active.json").read_text())

    def smoke(self, expected, *, timeout=150):
        deadline = time.monotonic() + timeout
        opener = build_opener(ProxyHandler({}))
        last = "not ready"
        while time.monotonic() < deadline:
            try:
                live = self.inspect_pair()
                require({name: live[name]["Image"] for name in SERVICES} == expected, "Running image mismatch")
                require(all(live[name]["State"].get("Health", {}).get("Status") == "healthy" for name in SERVICES),
                        "Service health not ready")
                before = self.pointer()
                code = (
                    "import json,urllib.request; "
                    "base='http://127.0.0.1:8000'; "
                    "paths=['/health/ready','/api/v1/overview','/api/v1/operations/summary']; "
                    "print(json.dumps([json.load(urllib.request.urlopen(base+p,timeout=10)) for p in paths]))"
                )
                payload = json.loads(run(["docker", "exec", live["api"]["Id"], "python", "-c", code], timeout=35))
                require(payload[0] == {"status": "ready"}, "API not ready")
                after = self.pointer()
                require(before["activation_id"] == after["activation_id"], "Independent cache activation during smoke; retry")
                for value in payload[1:]:
                    require(value["activation_id"] == after["activation_id"] and value["gold_release_id"] == after["gold_release_id"]
                            and value["serving_mode"] == "CACHED", "Serving identity mismatch")
                require(payload[2]["data"]["cache_integrity"] == "VERIFIED", "Cache integrity unavailable")
                for base in ["http://127.0.0.1:8502"] + ([self.public] if self.public else []):
                    for endpoint in ("/_stcore/health", "/"):
                        with opener.open(base + endpoint, timeout=8) as response:
                            require(response.status == 200 and bool(response.read(256)), "Frontend HTTP check failed")
                return after["activation_id"]
            except Exception as exc:
                last = str(exc)
                time.sleep(2)
        raise ReleaseError(f"Serving smoke failed: {last}")

    def snapshot(self):
        self.contract()
        require(not self.pending.exists(), "Unresolved deployment journal; run explicit recovery")
        live = self.live_ids()
        state = read_json(self.state) if self.state.exists() else None
        validate_state(state, live)
        return {"live": live, "state": state, "config_sha256": self.config_sha256}

    @contextmanager
    def lock(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(self.directory.is_dir() and not self.directory.is_symlink(), "Unsafe deployment directory")
        fd = os.open(self.directory / "deploy.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ReleaseError("Another serving deployment is active") from exc
            yield
        finally:
            os.close(fd)

    def image_id(self, ref):
        return json.loads(run(["docker", "image", "inspect", ref]))[0]["Id"]

    def pull(self, name, entry, commit):
        run(["docker", "pull", "--platform", PLATFORM, image_ref(name, entry["ref"])], timeout=300)
        item = json.loads(run(["docker", "image", "inspect", entry["ref"]]))[0]
        return verify_pulled_image(name, entry, item, commit)

    def backup(self, snapshot):
        refs = {}
        for name, identity in snapshot["live"].items():
            ref = f"nyc-v2-cd-rollback-{name}:{identity.split(':')[1]}"
            run(["docker", "tag", identity, ref])
            require(self.image_id(ref) == identity, "Rollback image not retained")
            refs[name] = ref
        return refs

    def apply(self, names, refs, path, expected_config):
        require(compose_digest(self.base) == self.expected_compose, "Compose changed during deployment")
        self.contract()
        require(self.config_sha256 == expected_config, "Resolved Compose configuration changed during deployment")
        atomic_json(path, {"services": {name: {"image": refs[name]} for name in SERVICES}})
        for name in names:
            self.compose("up", "-d", "--no-deps", "--no-build", "--pull", "never", "--force-recreate", name,
                         override=path, timeout=180)

    def restore(self, journal):
        before = journal["before"]
        for name in SERVICES:
            require(self.image_id(journal["rollback_refs"][name]) == before["live"][name], "Previous image unavailable")
        self.apply(journal["changed"], journal["rollback_refs"], self.directory / "rollback.compose.json", before["config_sha256"])
        activation = self.smoke(before["live"])
        if before["state"] is None:
            remove_file(self.state)
        else:
            atomic_json(self.state, before["state"])
        remove_file(self.pending)
        return activation

    def deploy(self, manifest, expected_snapshot, exercise=False):
        validate_manifest(manifest)
        require(manifest["compose_sha256"] == self.expected_compose, "Compose identity mismatch")
        with self.lock():
            before = self.snapshot()
            require(digest(before) == expected_snapshot, "Deployment state changed since authorization")
            changed = changed_services(before["state"], {n: manifest["images"][n]["input_sha256"] for n in SERVICES})
            baseline = self.smoke(before["live"])
            if not changed:
                return {"outcome": "no_change", "changed": [], "cache_activation_changed": False}
            # Pull only selected immutable digests; retain old IDs before any restart.
            entries = {n: dict(manifest["images"][n] if n in changed else before["state"]["images"][n])
                       for n in SERVICES}
            for name in changed:
                # The ID stored in deployment state is the runtime daemon's ID,
                # not the ID from the CI runner. Smoke/rollback compare local IDs.
                entries[name]["image_id"] = self.pull(name, entries[name], manifest["commit"])
            require(digest(self.snapshot()) == expected_snapshot, "Deployment state changed during image pulls")
            previous = self.backup(before)
            journal = {"before": before, "changed": changed, "rollback_refs": previous,
                       "commit": manifest["commit"], "compose_sha256": self.expected_compose}
            atomic_json(self.pending, journal)
            expected = {n: entries[n]["image_id"] for n in SERVICES}
            try:
                self.apply(changed, {n: entries[n]["ref"] for n in SERVICES}, self.directory / "candidate.compose.json", before["config_sha256"])
                activation = self.smoke(expected)
                if exercise:
                    raise ReleaseError("Authorized rollback exercise after candidate smoke")
                atomic_json(self.state, {"schema_version": 1, "commit": manifest["commit"], "images": entries})
                remove_file(self.pending)
                return {"outcome": "success", "changed": changed, "cache_activation_changed": baseline != activation}
            except BaseException as exc:
                print(f"Candidate deployment failed: {exc}", file=sys.stderr)
                try:
                    activation = self.restore(journal)
                except BaseException as rollback_error:
                    print(f"Rollback not verified: {rollback_error}", file=sys.stderr)
                    return {"outcome": "rollback_failed", "changed": changed}
                return {"outcome": "rolled_back", "changed": changed, "cache_activation_changed": baseline != activation}

    def recover(self, expected_commit):
        with self.lock():
            self.contract()
            require(self.pending.is_file(), "No pending deployment journal")
            journal = read_json(self.pending)
            require(journal["compose_sha256"] == self.expected_compose, "Recovery requires original Compose")
            require(journal["commit"] == expected_commit, "Recovery requires original authorized commit")
            self.restore(journal)
            return {"outcome": "rolled_back", "changed": journal["changed"]}
