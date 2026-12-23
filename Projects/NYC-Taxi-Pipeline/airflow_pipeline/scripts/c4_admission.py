"""Cloud infrastructure-cycle fence; existing business policy remains authoritative."""
from datetime import datetime, timezone
import os


def require_cloud_interval(dag_run, interval_end, *, environ=None, now=None):
    env = os.environ if environ is None else environ
    if env.get("NYC_V2_C4_CLOUD") != "true":
        if env.get("NYC_V2_AWS_SOURCE_MODE") == "ec2-instance":
            raise RuntimeError("Missing C4 cloud admission fence")
        return
    expected = datetime.fromisoformat(env["NYC_V2_C4_INTERVAL_END"])
    deadline = datetime.fromisoformat(env["NYC_V2_C4_ADMISSION_DEADLINE"])
    current = datetime.now(timezone.utc) if now is None else now
    if (expected.tzinfo is None or deadline.tzinfo is None or current.tzinfo is None
            or interval_end != expected or str(dag_run.run_type) != "scheduled"
            or not expected <= current < deadline):
        raise RuntimeError("Outside approved C4 infrastructure admission cycle")
