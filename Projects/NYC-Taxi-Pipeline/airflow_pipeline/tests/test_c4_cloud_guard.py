"""Pure C4 contract tests; no Docker, AWS, SSH or shutdown."""
import importlib.util
from datetime import datetime, timezone, timedelta
from pathlib import Path
import copy
import hashlib

import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("runtime_guard", PROJECT / "cloud-runtime/runtime_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def observation():
    start, end = guard.expected_interval(datetime(2026, 12, 22, 7, tzinfo=timezone.utc))
    boot = end - timedelta(minutes=5)
    evidence = {
        "dag_id": guard.DAG_ID, "run_type": "scheduled", "interval_start": start,
        "interval_end": end, "run_state": "success", "run_ended_at": end + timedelta(minutes=3),
        "discovery_action": "NO_CHANGE", "completion_action": "SKIP",
        "force_content_verification": True,
        **{key: True for key in ("all_tasks_terminal", "admission_fenced",
           "worker_and_processes_quiescent", "state_committed_no_owner_or_pending",
           "exact_vps_identity_and_no_reservation", "warehouse_absence_verified",
           "durable_evidence_verified", "services_gracefully_stopped")}
    }
    return evidence, {"expected_start": start, "expected_end": end, "boot_started_at": boot}


def test_exact_no_change_only():
    evidence, args = observation()
    assert guard.stop_decision(evidence, **args) == "ELIGIBLE_FOR_OWNER_APPROVED_STOP"


@pytest.mark.parametrize("field,value", [
    ("run_type", "manual"), ("run_state", "failed"), ("interval_end", None),
    ("run_ended_at", datetime(2026, 12, 20, tzinfo=timezone.utc)),
    ("force_content_verification", False), ("discovery_action", "OWNER_BUSY"),
    ("completion_action", "COMPLETED"), ("all_tasks_terminal", False),
    ("admission_fenced", False), ("worker_and_processes_quiescent", False),
    ("state_committed_no_owner_or_pending", False), ("exact_vps_identity_and_no_reservation", False),
    ("warehouse_absence_verified", False), ("durable_evidence_verified", False),
    ("services_gracefully_stopped", False),
])
def test_each_missing_or_stale_proof_blocks(field, value):
    evidence, args = observation()
    evidence[field] = value
    assert guard.stop_decision(evidence, **args) != "ELIGIBLE_FOR_OWNER_APPROVED_STOP"


def test_changed_requires_certified_completed_delivery():
    evidence, args = observation()
    evidence.update(discovery_action="CANDIDATE_RESERVED", completion_action="COMPLETED")
    assert guard.stop_decision(evidence, **args) == "UNKNOWN_DELIVERY"
    evidence["certified_delivery_verified"] = True
    assert guard.stop_decision(evidence, **args) == "ELIGIBLE_FOR_OWNER_APPROVED_STOP"


def test_expected_interval_before_and_at_schedule():
    at = datetime(2026, 12, 22, 6, tzinfo=timezone.utc)
    assert guard.expected_interval(at) == (at - timedelta(days=1), at)
    assert guard.expected_interval(at - timedelta(seconds=1)) == (at - timedelta(days=2), at - timedelta(days=1))


@pytest.mark.parametrize("state,passed,receipt,expected", [
    ("stopped", True, False, "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"),
    ("stopped", True, True, "STOPPED_VERIFIED"),
    ("running", True, False, "ALERT_RUNTIME_DEADLINE"),
    ("running", False, False, "OBSERVE"), ("terminated", True, False, "ALERT_UNEXPECTED_STATE"),
])
def test_watchdog(state, passed, receipt, expected):
    assert guard.watchdog_decision(expected_instance="i-a", observed_instance="i-a", state=state,
                                   deadline_passed=passed, fresh_matching_stop_receipt=receipt) == expected
    assert guard.watchdog_decision(expected_instance="i-a", observed_instance="i-b", state=state,
                                   deadline_passed=passed, fresh_matching_stop_receipt=receipt) == "ALERT_IDENTITY_UNKNOWN"


def test_compose_separation():
    compose = yaml.safe_load((PROJECT / "docker-compose.nyc-v2-cloud.yaml").read_text())
    services = compose["services"]
    assert set(services) == {"postgres", "redis", "airflow-scheduler", "airflow-worker"}
    assert compose["networks"]["control"]["internal"] is True
    worker = services["airflow-worker"]
    assert worker["environment"]["NYC_V2_REDSHIFT_RUNTIME_ENABLED"].endswith(":-false}")
    for name, service in services.items():
        assert "ports" not in service and "build" not in service and service["restart"] == "no"
        if name != "airflow-worker":
            assert service["networks"] == ["control"]
        for mount in service.get("volumes", []):
            assert mount["bind"]["create_host_path"] is False
            if name != "airflow-worker":
                assert mount["target"] != "/run/nyc-v2"
    assert services["airflow-scheduler"]["image"] == worker["image"]


def test_manifest_mutation_and_tag_rejected(tmp_path):
    names = ["docker-compose.nyc-v2-cloud.yaml"] + [
        "infra/redshift_serverless/" + name for name in ("backend.tf", "endpoints.tf", "iam.tf",
        "network.tf", "outputs.tf", "providers.tf", "redshift.tf", "security.tf", "variables.tf",
        "versions.tf", ".terraform.lock.hcl")]
    files = {}
    for name in names:
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(name)
        files[name] = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest = dict(schema=1, source_revision="a"*40, files=files,
                    **{k: "example/repo@sha256:" + "a"*64 for k in ("runtime_image","postgres_image","redis_image")})
    guard.check_manifest(manifest, tmp_path)
    bad = copy.deepcopy(manifest)
    bad["runtime_image"] = "example/repo:latest"
    with pytest.raises(ValueError):
        guard.check_manifest(bad, tmp_path)
    (tmp_path / names[0]).write_text("modified")
    with pytest.raises(ValueError):
        guard.check_manifest(manifest, tmp_path)


def test_mount_guard_requires_exact_volume_and_restored_state(tmp_path, monkeypatch):
    mount = tmp_path / "data"
    for name in ("postgres", "data/control/refresh", "data/delta", "logs", "private/worker"):
        (mount / name).mkdir(parents=True)
    (mount / "postgres/PG_VERSION").write_text("13\n")
    for name in ("refresh_state.json", ".refresh_state.lock"):
        (mount / "data/control/refresh" / name).write_text("{}")
    monkeypatch.setattr(guard, "MOUNT", mount)
    volume = "vol-0123456789abcdef0"
    answers = {"TARGET": str(mount), "UUID": "test-uuid", "SOURCE": "/dev/nvme1n1",
               "PKNAME": "", "SERIAL": volume.replace("-", "")}
    def fake(*args):
        return answers[args[3] if args[0] == "findmnt" else args[2]]
    monkeypatch.setattr(guard, "checked_output", fake)
    guard.check_mount("test-uuid", volume)
    answers["SERIAL"] = "volfffffffffffffffff"
    with pytest.raises(ValueError, match="Wrong EBS"):
        guard.check_mount("test-uuid", volume)
    answers["SERIAL"] = volume.replace("-", "")
    answers["TARGET"] = "/"
    with pytest.raises(ValueError, match="mount/UUID"):
        guard.check_mount("test-uuid", volume)
    answers["TARGET"] = str(mount)
    (mount / "postgres/PG_VERSION").write_text("14")
    with pytest.raises(ValueError, match="Postgres"):
        guard.check_mount("test-uuid", volume)


def test_release_export_reads_exact_commit_not_working_tree(tmp_path, monkeypatch):
    import subprocess
    import sys
    monkeypatch.syspath_prepend(str(PROJECT / "cloud-runtime"))
    import export_release
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    git("init", "-q")
    for name in export_release.PATHS:
        path = repo / export_release.PROJECT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("committed")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "test")
    rev = git("rev-parse", "HEAD")
    (repo / export_release.PROJECT / export_release.PATHS[0]).write_text("uncommitted")
    out = tmp_path / "release"
    digest = "example/repo@sha256:" + "a"*64
    export_release.export(repo, rev, out, (digest, digest, digest))
    assert (out / export_release.PATHS[0]).read_text() == "committed"
    assert (out / "manifest.json").is_file()
    with pytest.raises(FileExistsError):
        export_release.export(repo, rev, out, (digest, digest, digest))
