"""Offline behavior checks: no Airflow imports, AWS, Docker or host mutations."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch, Mock

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "cloud-runtime"))
sys.path.insert(0, str(PROJECT / "airflow_pipeline" / "scripts"))
from lifecycle_window import window
from watchdog import classify
from c4_admission import require_cloud_interval
from c4_lifecycle_observer import outcome
from host_lifecycle import Host
from package_watchdog import package
from runtime_guard import HOST_FILES

UTC = timezone.utc
END = datetime(2026, 12, 22, 6, tzinfo=UTC)
WAKE = END - timedelta(minutes=10)
AT = END + timedelta(minutes=5)
INSTANCE = "i-0123456789abcdef0"


def receipt(phase="RUNNING", **extra):
    return {"schema": 1, "instance_id": INSTANCE, "boot_id": "boot",
            "boot_at": WAKE.isoformat(), "interval_end": END.isoformat(),
            "observed_at": AT.isoformat(), "phase": phase, "manifest_sha256": "a"*64, **extra}


def watch(at=AT, state="running", data=None, modified=AT):
    return classify(at, INSTANCE, state, data, modified, wake_minute=350, max_minutes=60, manifest_sha256="a"*64)


class WindowTests(unittest.TestCase):
    def test_pre_6_targets_upcoming_interval(self):
        self.assertEqual(window(WAKE, 350, 60), (WAKE, END, WAKE + timedelta(hours=1)))

    def test_before_next_wake_uses_previous_cycle(self):
        self.assertEqual(window(WAKE - timedelta(seconds=1), 350, 60)[1], END - timedelta(days=1))

    def test_invalid_budget_or_wake(self):
        for wake, budget in [(360, 60), (350, 14), (350, 721), (-1, 60)]:
            with self.subTest(wake=wake, budget=budget), self.assertRaises(ValueError):
                window(AT, wake, budget)


class AdmissionTests(unittest.TestCase):
    env = {"NYC_V2_C4_CLOUD": "true", "NYC_V2_C4_INTERVAL_END": END.isoformat(),
           "NYC_V2_C4_ADMISSION_DEADLINE": (END + timedelta(minutes=30)).isoformat()}

    def test_allowed_exact_scheduled_interval(self):
        require_cloud_interval(SimpleNamespace(run_type="scheduled"), END, environ=self.env, now=AT)

    def test_manual_old_future_and_deadline_denied(self):
        for kind, end, now in [("manual", END, AT), ("scheduled", END-timedelta(days=1), AT),
                               ("scheduled", END+timedelta(days=1), AT),
                               ("scheduled", END, END-timedelta(seconds=1)),
                               ("scheduled", END, END+timedelta(minutes=30))]:
            with self.subTest(kind=kind, end=end, now=now), self.assertRaises(RuntimeError):
                require_cloud_interval(SimpleNamespace(run_type=kind), end, environ=self.env, now=now)

    def test_wsl_unchanged_ec2_missing_gate_denied(self):
        require_cloud_interval(SimpleNamespace(run_type="manual"), END, environ={})
        with self.assertRaises(RuntimeError):
            require_cloud_interval(SimpleNamespace(run_type="scheduled"), END,
                                   environ={"NYC_V2_AWS_SOURCE_MODE": "ec2-instance"})


class OutcomeTests(unittest.TestCase):
    def test_no_change_exact_revision(self):
        self.assertEqual(outcome({"action": "NO_CHANGE", "state_revision": 5},
                                 {"action": "SKIP"}, 5, "old"), "NO_CHANGE")

    def test_candidate_exact_commit(self):
        self.assertEqual(outcome({"action": "PENDING_EXISTS", "candidate_id": "c"},
                                 {"action": "COMPLETED", "candidate_id": "c", "state_revision": 9},
                                 9, "c"), "PENDING_EXISTS")

    def test_wrong_results_block(self):
        cases = [
            ({"action": "NO_CHANGE", "state_revision": 4}, {"action": "SKIP"}, 5, "c"),
            ({"action": "OWNER_BUSY"}, {"action": "SKIP"}, 5, "c"),
            ({"action": "PENDING_EXISTS", "candidate_id": "c"},
             {"action": "COMPLETED", "candidate_id": "c", "state_revision": 5}, 5, "other"),
            ({"action": "CANDIDATE_RESERVED", "candidate_id": "c"}, {"action": "SKIP"}, 5, "c"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                outcome(*args)


class WatchdogTests(unittest.TestCase):
    def test_watchdog_states(self):
        for at, state, data, modified, expected in [
            (WAKE, "stopped", None, None, "AWAIT_WAKE"),
            (AT, "stopped", None, None, "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"),
            (AT, "running", None, None, "ALERT_HEARTBEAT_MISSING"),
            (AT, "running", receipt(), AT, "OBSERVED_RUNTIME"),
            (AT, "running", receipt("UNKNOWN"), AT, "ALERT_RUNTIME_UNKNOWN"),
            (AT, "stopped", receipt(), AT, "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"),
            (AT, "stopped", receipt("STOP_REQUESTED"), AT, "STOPPED_VERIFIED"),
            (AT, "stopping", receipt("STOP_REQUESTED"), AT, "STOP_PENDING"),
            (AT+timedelta(minutes=11), "running", receipt("STOP_REQUESTED"), AT, "ALERT_STOP_NOT_OBSERVED"),
            (AT+timedelta(minutes=11), "running", receipt(), AT, "ALERT_HEARTBEAT_MISSING"),
            (END+timedelta(hours=1), "running", receipt(), AT, "ALERT_RUNTIME_DEADLINE"),
            (AT, "stopped", receipt("STOP_REQUESTED", instance_id="wrong"), AT,
             "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"),
            (AT, "stopped", receipt("STOP_REQUESTED", interval_end=(END-timedelta(days=1)).isoformat()), AT,
             "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"),
            (AT, "terminated", receipt(), AT, "ALERT_UNEXPECTED_INSTANCE_STATE"),
            (AT, "running", receipt(), AT-timedelta(minutes=20), "ALERT_HEARTBEAT_MISSING"),
        ]:
            with self.subTest(at=at, state=state, expected=expected):
                self.assertEqual(watch(at, state, data, modified), expected)


class HostSequenceTests(unittest.TestCase):
    def test_safe_stop_order_and_failure_blocks_poweroff(self):
        for fail in (None, "scheduler", "observe", "warehouse", "worker", "publish", "mount"):
            with self.subTest(fail=fail), TemporaryDirectory() as tmp:
                host = Host.__new__(Host)
                host.evidence_dir = Path(tmp)
                host.marker = host.evidence_dir / "last_window.json"
                host.config = {"filesystem_uuid": "uuid", "volume_id": "vol-12345678"}
                host.boot, host.end, host.deadline = WAKE, END, END+timedelta(minutes=60)
                host.admission_deadline = END+timedelta(minutes=30)
                events = []
                host.bootstrap = lambda: events.append("bootstrap")
                host.verify_network = lambda: None
                host.fence_metadata = lambda: None
                def publish(phase, **kwargs):
                    events.append(phase)
                    if fail == "publish" and phase == "STOP_REQUESTED":
                        raise RuntimeError("publish blocked")
                host.publish = publish
                def stop(name):
                    events.append(name)
                    if fail in {"scheduler", "worker"} and name == "airflow-"+fail:
                        raise RuntimeError("unclean stop")
                host.stop_service = stop
                def observe(mode):
                    events.append(mode)
                    if mode == "poll":
                        return {"status": "TERMINAL"}
                    if fail == "observe":
                        raise RuntimeError("proof blocked")
                    return {"dag_id": "nyc_taxi_refresh_discovery", "run_type": "scheduled",
                            "interval_start": (END-timedelta(days=1)).isoformat(),
                            "interval_end": END.isoformat(), "run_state": "success",
                            "run_ended_at": AT.isoformat(), "force_content_verification": True,
                            "discovery_action": "NO_CHANGE", "completion_action": "SKIP",
                            "all_tasks_terminal": True, "state_committed_no_owner_or_pending": True,
                            "exact_vps_identity_and_no_reservation": True,
                            "warehouse_absence_verified": fail != "warehouse", "state_revision": 9}
                host.observe = observe
                def command(*args, **kwargs):
                    events.append(args[0])
                    return ""
                with patch("host_lifecycle.now", return_value=AT), patch("host_lifecycle.command", side_effect=command), patch(
                    "host_lifecycle.check_mount", side_effect=RuntimeError("wrong mount") if fail == "mount" else None
                ):
                    if fail:
                        with self.assertRaises(RuntimeError):
                            host.run()
                        self.assertNotIn("systemctl", events)
                    else:
                        host.run()
                        self.assertLess(events.index("airflow-scheduler"), events.index("proof"))
                        self.assertLess(events.index("proof"), events.index("airflow-worker"))
                        self.assertLess(events.index("sync"), events.index("STOP_REQUESTED"))
                        self.assertEqual(events[-1], "systemctl")
                        self.assertEqual(json.loads(host.marker.read_text())["phase"], "STOP_REQUESTED")

    def test_package_is_reproducible_and_release_contains_host_files(self):
        import zipfile
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.zip", Path(tmp)/"b.zip"
            package(PROJECT/"cloud-runtime", a)
            package(PROJECT/"cloud-runtime", b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with zipfile.ZipFile(a) as archive:
                self.assertEqual(set(archive.namelist()), {"watchdog.py", "lifecycle_window.py"})
            self.assertTrue(all((PROJECT / name).is_file() for name in HOST_FILES))


if __name__ == "__main__":
    unittest.main()
