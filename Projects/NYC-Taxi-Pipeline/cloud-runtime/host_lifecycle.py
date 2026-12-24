"""Dedicated EC2 host lifecycle. Disabled until explicit fenced C4-C approval.

No data scheduling, mutating recovery, Git pull, image build or Terraform.
Only the verified system service may run this supervisor. A failure leaves
containers/state intact and reports UNKNOWN; it never force-stops EC2.
"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

from lifecycle_window import window
from runtime_guard import check_manifest, check_mount, stop_decision, MOUNT, check_cutover_receipt

UTC = timezone.utc
BUCKET = "nyc-v2-raw-438336772967-eu-central-1-an"
KEY = "cloud-runtime/health/heartbeat.json"
PROJECT = "nyc-v2-cloud"
SERVICES = ("airflow-scheduler", "airflow-worker", "redis", "postgres")
BASE_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root",
            "AWS_CONFIG_FILE": "/dev/null", "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
            "AWS_REGION": "eu-central-1", "AWS_DEFAULT_REGION": "eu-central-1",
            "AWS_EC2_METADATA_V1_DISABLED": "true", "AWS_PAGER": ""}


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def now():
    return datetime.now(UTC)


def command(*args, timeout=30, env=None):
    proc = subprocess.run(args, env=env or BASE_ENV, text=True, capture_output=True,
                          timeout=timeout, check=False)
    require(proc.returncode == 0, "Command blocked: " + args[0])
    return proc.stdout


def private(path):
    path = Path(path)
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and path.stat().st_uid == 0 and not path.stat().st_mode & 0o077,
            "Expected root-owned private configuration")
    return path


def atomic(path, value):
    """Persist exact evidence before changing infrastructure; no overwrite of live state."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        os.chmod(tmp, 0o600)
        json.dump(value, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def instance_document():
    # Ignore ambient proxies; require the IMDSv2 token and exact account/region.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    root = "http://169.254.169.254/latest/"
    token = opener.open(urllib.request.Request(root + "api/token", method="PUT",
                        headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=3).read().decode()
    data = opener.open(urllib.request.Request(root + "dynamic/instance-identity/document",
                       headers={"X-aws-ec2-metadata-token": token}), timeout=3).read()
    return json.loads(data)


class Host:
    def __init__(self, path):
        self.config = json.loads(private(path).read_text())
        c = self.config
        require(c.get("approved_fenced_launch") is True and c.get("approved_safe_stop") is True,
                "No approved fenced launch and safe-stop policy")
        require(re.fullmatch(r"i-[0-9a-f]{8,17}", c["instance_id"]), "Invalid instance ID")
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        btime = next(line.split()[1] for line in Path("/proc/stat").read_text().splitlines()
                     if line.startswith("btime "))
        self.boot = datetime.fromtimestamp(int(btime), UTC)
        self.wake, self.end, self.deadline = window(now(), c["wake_minute_utc"], c["max_runtime_minutes"])
        drain = c["drain_minutes"]
        require(type(drain) is int and 5 <= drain <= 120, "Reviewed drain allowance required")
        self.admission_deadline = self.deadline - timedelta(minutes=drain)
        require(self.admission_deadline >= self.end + timedelta(minutes=5),
                "Wake window leaves no admission capacity")
        require(self.wake <= self.boot < self.admission_deadline and now() < self.admission_deadline,
                "Boot outside approved wake window")
        doc = instance_document()
        require(doc["instanceId"] == c["instance_id"] and doc["accountId"] == "438336772967"
                and doc["region"] == "eu-central-1", "Wrong EC2 identity")
        check_mount(c["filesystem_uuid"], c["volume_id"])
        receipt_path = private(c["cutover_receipt"])
        raw = receipt_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == c["cutover_receipt_sha256"],
                "Cutover receipt differs from owner-approved digest")
        check_cutover_receipt(json.loads(raw), c)
        self.release = Path(c["release_dir"])
        require(self.release.is_absolute() and self.release.resolve(strict=True) == self.release,
                "Exact immutable release directory required")
        manifest_path = self.release / "manifest.json"
        require(hashlib.sha256(manifest_path.read_bytes()).hexdigest() == c["manifest_sha256"],
                "Manifest not the explicitly approved revision")
        manifest = json.loads(manifest_path.read_text())
        check_manifest(manifest, self.release)
        from runtime_guard import HOST_FILES
        require(set(HOST_FILES) <= set(manifest["files"]),
                "Lifecycle executable missing from manifest")
        # All runtime release files must remain root-owned and non-writable
        # by unprivileged services. This includes the executing host scripts.
        for path in [self.release, *self.release.rglob("*")]:
            require(not path.is_symlink() and path.stat().st_uid == 0
                    and not path.stat().st_mode & 0o022, "Mutable release path")
        require(Path(__file__).resolve().parent == self.release / "cloud-runtime",
                "Supervisor not executing from approved release directory")
        self.env = dict(BASE_ENV, NYC_RUNTIME_RELEASE_DIR=str(self.release),
                        NYC_V2_C4_INTERVAL_END=self.end.isoformat(),
                        NYC_V2_C4_ADMISSION_DEADLINE=self.admission_deadline.isoformat(),
                        **{env: manifest[key] for env, key in (
                            ("NYC_RUNTIME_IMAGE", "runtime_image"),
                            ("NYC_POSTGRES_IMAGE", "postgres_image"), ("NYC_REDIS_IMAGE", "redis_image"))})
        self.compose = ["docker", "compose", "--project-name", PROJECT,
                        "--env-file", str(private(c["compose_env"])), "-f",
                        str(self.release / "docker-compose.nyc-v2-cloud.yaml")]
        self.evidence_dir = MOUNT / "lifecycle"
        require(self.evidence_dir.is_dir() and self.evidence_dir.resolve() == self.evidence_dir
                and self.evidence_dir.stat().st_uid == 0
                and not self.evidence_dir.stat().st_mode & 0o077, "Private lifecycle directory required")
        self.receipt = self.evidence_dir / "heartbeat.json"
        self.marker = self.evidence_dir / "last_window.json"
        self.manifest_digest = c["manifest_sha256"]
        self.started = False

    def dc(self, *args, timeout=30):
        return command(*self.compose, *args, timeout=timeout, env=self.env)

    def publish(self, phase, **extra):
        value = {"schema": 1, "instance_id": self.config["instance_id"],
                 "boot_id": self.boot_id, "boot_at": self.boot.isoformat(),
                 "interval_end": self.end.isoformat(), "observed_at": now().isoformat(),
                 "manifest_sha256": self.manifest_digest, "phase": phase, **extra}
        atomic(self.receipt, value)
        command("aws", "s3api", "put-object", "--bucket", BUCKET, "--key", KEY,
                "--body", str(self.receipt), "--server-side-encryption", "AES256",
                "--expected-bucket-owner", "438336772967", timeout=30)

    def observe(self, mode):
        output = self.dc("exec", "-T", "airflow-worker", "python", "-m",
                         "scripts.c4_lifecycle_observer", mode, self.end.isoformat(), timeout=180)
        rows = [line.split("=", 1)[1] for line in output.splitlines()
                if line.startswith("C4_OBSERVATION=")]
        require(len(rows) == 1, "Ambiguous worker observation")
        return json.loads(rows[0])

    def stop_service(self, name):
        cid = self.dc("ps", "-aq", name).strip()
        require(re.fullmatch(r"[a-f0-9]{12,64}", cid), "Unexpected service identity")
        self.dc("stop", "--timeout", "120", name, timeout=150)
        info = json.loads(command("docker", "inspect", "--format", "{{json .State}}", cid))
        require(info["Status"] == "exited" and info["ExitCode"] == 0
                and not info["OOMKilled"] and not info["Error"], "Unclean container stop")

    def fence_metadata(self):
        # Docker must be using the reviewed iptables backend. Fail closed if
        # DOCKER-USER is absent (e.g. unsupported nftables configuration).
        rule = ("-i", "nyc-c4-control", "-d", "169.254.169.254/32", "-j", "REJECT")
        try:
            command("iptables", "-C", "DOCKER-USER", *rule)
        except RuntimeError:
            command("iptables", "-I", "DOCKER-USER", "1", *rule)
        command("iptables", "-C", "DOCKER-USER", *rule)

    def verify_network(self):
        worker = self.dc("ps", "-q", "airflow-worker").strip()
        require(bool(worker), "Worker missing")
        worker = command("docker", "inspect", "--format", "{{.Id}}", worker).strip()
        network = json.loads(command("docker", "network", "inspect",
                                     PROJECT + "_egress"))[0]
        require(network["Options"]["com.docker.network.bridge.name"] == "nyc-c4-egress"
                and not network["EnableIPv6"] and set(network["Containers"]) == {worker},
                "Egress network must contain only the worker")
        control = json.loads(command("docker", "network", "inspect",
                                     PROJECT + "_control"))[0]
        require(control["Internal"] and not control["EnableIPv6"]
                and control["Options"]["com.docker.network.bridge.name"] == "nyc-c4-control",
                "Control network not isolated")

    def bootstrap(self):
        # Restarts after uncertain prior writes require explicit owner recovery,
        # not deletion of a marker or a second production admission.
        if self.marker.exists():
            previous = json.loads(self.marker.read_text())
            require(previous["phase"] == "STOP_REQUESTED" and
                    previous["interval_end"] < self.end.isoformat(),
                    "Previous lifecycle unresolved or duplicate wake")
        require(not self.dc("ps", "-q", "--status", "running").strip(),
                "Unexpected already-running cloud services")
        require(not command("docker", "ps", "-q").strip(), "Dedicated host not quiescent")
        # No image fetch on boot; the reviewed release must have been staged.
        for name in ("NYC_RUNTIME_IMAGE", "NYC_POSTGRES_IMAGE", "NYC_REDIS_IMAGE"):
            command("docker", "image", "inspect", self.env[name])
        self.fence_metadata()
        atomic(self.marker, {"interval_end": self.end.isoformat(), "phase": "STARTED"})
        self.started = True
        self.publish("STARTING")
        self.dc("up", "-d", "--pull", "never", "--no-build",
                "postgres", "redis", "airflow-worker", timeout=180)
        self.verify_network()
        self.dc("exec", "-T", "airflow-worker", "airflow", "db", "check-migrations",
                "--migration-wait-timeout", "15", timeout=40)
        for attempt in range(3):
            try:
                require(self.observe("boot") == {"boot_ready": True}, "Boot preflight blocked")
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                if attempt == 2 or now() >= self.admission_deadline:
                    raise
                self.publish("STARTING")
                time.sleep(10)
        # Prevent catchup=False from starting yesterday's missed interval.
        # Airflow alone schedules the completed interval after 06:00 UTC.
        while now() < self.end:
            self.publish("AWAIT_INTERVAL")
            time.sleep(min(30, max(1, (self.end - now()).total_seconds())))
        require(now() < self.admission_deadline, "Boot exhausted admission window")
        self.dc("up", "-d", "--pull", "never", "--no-build", "airflow-scheduler", timeout=120)

    def run(self):
        lock = self.evidence_dir / "host.lock"
        with lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.bootstrap()
            while now() < self.deadline:
                self.publish("RUNNING" if now() < self.admission_deadline else "DRAINING")
                self.verify_network()
                self.fence_metadata()
                status = self.observe("poll")["status"]
                if status == "TERMINAL":
                    break
                require(status == "WAIT", "Expected run failed")
                time.sleep(60)
            else:
                raise RuntimeError("Runtime deadline; owner drain/recovery required")
            # No API service, no external Docker access outside approved owner:
            # stopping the sole scheduler fences new admissions. Re-read all
            # metadata and real side effects after the fence. No manual trigger.
            self.stop_service("airflow-scheduler")
            self.publish("DRAINING")
            evidence = self.observe("proof")
            for key in ("interval_start", "interval_end", "run_ended_at"):
                evidence[key] = datetime.fromisoformat(evidence[key])
            evidence["admission_fenced"] = True
            for name in SERVICES[1:]:
                self.stop_service(name)
            require(not command("docker", "ps", "-q").strip(), "Unexpected live container")
            evidence.update(worker_and_processes_quiescent=True,
                            services_gracefully_stopped=True, durable_evidence_verified=True)
            decision = stop_decision(evidence, expected_start=self.end - timedelta(days=1),
                                     expected_end=self.end, boot_started_at=self.boot)
            require(decision == "ELIGIBLE_FOR_OWNER_APPROVED_STOP", decision)
            check_mount(self.config["filesystem_uuid"], self.config["volume_id"])
            # sync all durable DB/state/log writes before publishing stop request.
            command("sync", "-f", str(MOUNT), timeout=120)
            serial = {k: v.isoformat() if isinstance(v, datetime) else v for k, v in evidence.items()}
            atomic(self.evidence_dir / "stop_proof.json", serial)
            self.publish("STOP_REQUESTED", outcome=evidence["discovery_action"],
                         state_revision=evidence["state_revision"])
            atomic(self.marker, {"interval_end": self.end.isoformat(), "phase": "STOP_REQUESTED"})
            command("systemctl", "poweroff", "--no-block")
            # EC2 instance-initiated shutdown is configured to STOP, not terminate.
            # Only the external watchdog can independently observe EC2 stopped.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    host = None
    try:
        host = Host(args.config)
        host.run()
    except Exception as exc:
        if host is not None and host.started:
            try:
                atomic(host.marker, {"interval_end": host.end.isoformat(), "phase": "UNKNOWN"})
                host.publish("UNKNOWN")
            except Exception:
                pass
        print("C4_LIFECYCLE_BLOCKED=" + type(exc).__name__, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
