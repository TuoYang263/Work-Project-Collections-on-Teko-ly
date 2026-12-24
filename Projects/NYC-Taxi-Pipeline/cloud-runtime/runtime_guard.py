"""Read-only guards and lifecycle decisions for C4; never launch or stop EC2.

Runtime evidence must be supplied by real Airflow/worker/VPS/AWS observers.
An incomplete, stale or ambiguous observation always blocks a clean stop.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import re
import subprocess

UTC = timezone.utc
DAG_ID = "nyc_taxi_refresh_discovery"
DIGEST = re.compile(r"^[A-Za-z0-9._:/-]+@sha256:[0-9a-f]{64}$")
REVISION = re.compile(r"^[0-9a-f]{40}$")
MOUNT = Path("/srv/nyc-runtime-data")
HOST_FILES = (
    "cloud-runtime/runtime_guard.py", "cloud-runtime/host_lifecycle.py",
    "cloud-runtime/lifecycle_window.py", "cloud-runtime/watchdog.py",
    "cloud-runtime/nyc-runtime.service", "cloud-runtime/docker-mount-guard.conf",
    "cloud-runtime/mount_guard.py", "cloud-runtime/package_watchdog.py",
)



def check_cutover_receipt(receipt, config):
    """Validate owner-reviewed historical transfer evidence, not live IAM proof."""
    fields = {"schema", "writer", "instance_id", "volume_id", "filesystem_uuid",
              "backup_manifest_sha256", "restore_evidence_sha256",
              "fence_evidence_sha256", "approval_evidence_sha256"}
    if not isinstance(receipt, dict) or set(receipt) != fields:
        raise ValueError("Missing or unexpected cutover receipt fields")
    if type(receipt["schema"]) is not int or receipt["schema"] != 1 or receipt["writer"] != "ec2":
        raise ValueError("Cloud writer transfer not approved")
    for key in ("instance_id", "volume_id", "filesystem_uuid"):
        if not isinstance(receipt[key], str) or not receipt[key] or receipt[key] != config.get(key):
            raise ValueError("Cutover target identity mismatch")
    for key in fields - {"schema", "writer", "instance_id", "volume_id", "filesystem_uuid"}:
        if not isinstance(receipt[key], str) or not re.fullmatch(r"[0-9a-f]{64}", receipt[key]):
            raise ValueError("Invalid cutover evidence digest")


def rollback_decision(*, cloud_fenced, cloud_write_status, original_restore_verified,
                      latest_restore_verified, reconciled, no_pending_or_owner,
                      vps_and_external_effects_verified):
    """Operator planning gate only; inputs require independent live evidence.

    Never grants permissions or starts a writer. UNKNOWN cannot reuse old state.
    """
    if cloud_fenced is not True:
        return "BLOCK_CLOUD_WRITER"
    if cloud_write_status not in ("NONE_PROVEN", "WRITTEN", "UNKNOWN"):
        return "BLOCK_UNKNOWN_STATUS"
    if no_pending_or_owner is not True or vps_and_external_effects_verified is not True:
        return "RECONCILE_EXISTING_RECOVERY"
    if cloud_write_status == "NONE_PROVEN":
        return ("REVIEW_ORIGINAL_RESTORE" if original_restore_verified is True
                else "BLOCK_ORIGINAL_RESTORE")
    if reconciled is not True or latest_restore_verified is not True:
        return "RECONCILE_LATEST_CLOUD"
    return "REVIEW_LATEST_RESTORE"


def expected_interval(now):
    """Most recently completed daily 06:00 UTC data interval."""
    if now.tzinfo is None:
        raise ValueError("UTC-aware timestamp required")
    utc = now.astimezone(UTC)
    end = utc.replace(hour=6, minute=0, second=0, microsecond=0)
    if utc < end:
        end -= timedelta(days=1)
    return end - timedelta(days=1), end


def stop_decision(evidence, *, expected_start, expected_end, boot_started_at):
    """Pure conservative predicate, not a shutdown authorization.

    A scheduled run must be the exact interval, not a manual or stale success.
    Additional observations MUST be made after fencing/rechecking; booleans
    represent independently verified results, never inferred from CPU idle.
    """
    if any(v.tzinfo is None for v in (expected_start, expected_end, boot_started_at)):
        return "UNKNOWN_TIME"
    if expected_end - expected_start != timedelta(days=1):
        return "UNKNOWN_INTERVAL"
    if (
        evidence.get("dag_id") != DAG_ID
        or evidence.get("run_type") != "scheduled"
        or evidence.get("interval_start") != expected_start
        or evidence.get("interval_end") != expected_end
        or evidence.get("run_state") != "success"
    ):
        return "WAIT_OR_RECONCILE_EXPECTED_RUN"
    ended = evidence.get("run_ended_at")
    if not isinstance(ended, datetime) or ended.tzinfo is None or ended < boot_started_at:
        return "STALE_RUN"
    if evidence.get("force_content_verification") is not (expected_start.astimezone(UTC).weekday() == 0):
        return "UNKNOWN_WEEKLY_VERIFICATION"
    discovery = evidence.get("discovery_action")
    # SKIP is insufficient: no-change and policy-denied/recovery are different.
    if discovery == "NO_CHANGE":
        if evidence.get("completion_action") != "SKIP":
            return "UNKNOWN_OUTCOME"
    elif discovery in {"CANDIDATE_RESERVED", "PENDING_EXISTS", "RECOVERY_REQUIRED"}:
        if evidence.get("certified_delivery_verified") is not True or evidence.get("completion_action") != "COMPLETED":
            return "UNKNOWN_DELIVERY"
    else:
        return "UNKNOWN_OUTCOME"
    for field in (
        "all_tasks_terminal",
        "admission_fenced",
        "worker_and_processes_quiescent",
        "state_committed_no_owner_or_pending",
        "exact_vps_identity_and_no_reservation",
        "warehouse_absence_verified",
        "durable_evidence_verified",
        "services_gracefully_stopped",
    ):
        if evidence.get(field) is not True:
            return "BLOCKED_" + field.upper()
    return "ELIGIBLE_FOR_OWNER_APPROVED_STOP"


def watchdog_decision(*, expected_instance, observed_instance, state,
                      deadline_passed, fresh_matching_stop_receipt):
    """External observer decision only: no force-stop or ownership mutation."""
    if not expected_instance or observed_instance != expected_instance:
        return "ALERT_IDENTITY_UNKNOWN"
    if state == "stopped" and fresh_matching_stop_receipt is True:
        return "STOPPED_VERIFIED"
    if state == "stopped" and deadline_passed is True:
        return "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"
    if state in {"running", "pending", "stopping"}:
        return "ALERT_RUNTIME_DEADLINE" if deadline_passed is True else "OBSERVE"
    return "ALERT_UNEXPECTED_STATE" if state != "stopped" else "OBSERVE"


def check_manifest(manifest, release_dir):
    """Validate immutable candidate identity and local release file hashes."""
    required = {"schema", "source_revision", "runtime_image", "postgres_image",
                "redis_image", "files"}
    if set(manifest) != required or type(manifest["schema"]) is not int or manifest["schema"] != 1:
        raise ValueError("Invalid runtime manifest")
    if not isinstance(manifest["source_revision"], str) or not REVISION.fullmatch(manifest["source_revision"]):
        raise ValueError("Full source revision required")
    for field in ("runtime_image", "postgres_image", "redis_image"):
        if not isinstance(manifest[field], str) or not DIGEST.fullmatch(manifest[field]):
            raise ValueError("Only immutable repository digests are permitted")
    files = manifest["files"]
    required_files = {"docker-compose.nyc-v2-cloud.yaml"} | {
        "infra/redshift_serverless/" + name for name in (
            "backend.tf", "endpoints.tf", "iam.tf", "network.tf",
            "outputs.tf", "providers.tf", "redshift.tf", "security.tf",
            "variables.tf", "versions.tf", ".terraform.lock.hcl"
        )
    }
    if not isinstance(files, dict) or not required_files <= set(files):
        raise ValueError("Missing runtime release files")
    root = Path(release_dir).resolve(strict=True)
    for name, digest in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Unsafe release path")
        path = root / relative
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise ValueError("Missing or unsafe runtime release file")
        if not isinstance(digest, str) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Runtime release checksum mismatch")


def checked_output(*args):
    return subprocess.check_output(args, text=True, timeout=10).strip()


def check_mount(expected_uuid, expected_volume):
    """Verify exact mounted filesystem plus Nitro EBS serial. No formatting."""
    if not re.fullmatch(r"[a-zA-Z0-9-]+", expected_uuid) or not re.fullmatch(r"vol-[0-9a-f]{8,17}", expected_volume):
        raise ValueError("Expected UUID and EBS volume ID required")
    if not MOUNT.is_dir() or MOUNT.resolve() != MOUNT:
        raise ValueError("Unsafe data mount")
    target = checked_output("findmnt", "-n", "-o", "TARGET", "--mountpoint", str(MOUNT))
    uuid = checked_output("findmnt", "-n", "-o", "UUID", "--mountpoint", str(MOUNT))
    device = checked_output("findmnt", "-n", "-o", "SOURCE", "--mountpoint", str(MOUNT))
    if target != str(MOUNT) or uuid != expected_uuid or not device.startswith("/dev/"):
        raise ValueError("Exact EBS mount/UUID not verified")
    parent = checked_output("lsblk", "-ndo", "PKNAME", device)
    disk = "/dev/" + parent if parent else device
    serial = checked_output("lsblk", "-ndo", "SERIAL", disk)
    if serial.replace("-", "") != expected_volume.replace("-", ""):
        raise ValueError("Wrong EBS volume serial")
    for relative in ("postgres/PG_VERSION", "data/control/refresh/refresh_state.json",
                     "data/control/refresh/.refresh_state.lock", "data/delta", "logs", "private/worker"):
        path = MOUNT / relative
        if not path.exists() or path.resolve() != path:
            raise ValueError("Missing or unsafe restored data")
    if (MOUNT / "postgres/PG_VERSION").read_text().strip() != "13":
        raise ValueError("Restored Postgres major version mismatch")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--volume-id", required=True)
    args = parser.parse_args()
    check_manifest(json.loads(args.manifest.read_text()), args.release_dir)
    check_mount(args.uuid, args.volume_id)
    print("READ_ONLY_GUARDS_PASS; not a cutover or launch authorization")
