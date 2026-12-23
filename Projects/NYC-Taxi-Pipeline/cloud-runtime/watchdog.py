"""Infrastructure-only independent observer. Never starts/stops an instance.

Scheduled Lambda is out of the EC2 failure domain. No TLC, data scheduler,
Airflow API, owner reset, or production writes. Missing telemetry is a fault.
"""
from datetime import datetime, timedelta, timezone
import json
import os

from lifecycle_window import window

UTC = timezone.utc


def classify(now, instance_id, state, receipt, modified, *, wake_minute, max_minutes, manifest_sha256):
    wake, end, deadline = window(now, wake_minute, max_minutes)
    start_grace = timedelta(minutes=10)
    if state not in {"pending", "running", "stopping", "stopped"}:
        return "ALERT_UNEXPECTED_INSTANCE_STATE"
    if receipt is not None:
        try:
            seen = datetime.fromisoformat(receipt["observed_at"])
            boot = datetime.fromisoformat(receipt["boot_at"])
            valid = (receipt["schema"] == 1 and receipt["instance_id"] == instance_id
                     and receipt["interval_end"] == end.isoformat()
                     and receipt["manifest_sha256"] == manifest_sha256
                     and bool(receipt["boot_id"]) and wake <= boot <= seen <= now
                     and modified is not None and abs(modified - seen) <= timedelta(minutes=2))
        except (KeyError, TypeError, ValueError):
            valid = False
    else:
        valid = False
    if valid and receipt.get("phase") == "STOP_REQUESTED" and seen >= end:
        if state == "stopped":
            return "STOPPED_VERIFIED"
        if state in {"running", "stopping"} and now - seen <= start_grace:
            return "STOP_PENDING"
        return "ALERT_STOP_NOT_OBSERVED"
    if now >= deadline:
        return "ALERT_RUNTIME_DEADLINE" if state != "stopped" else "ALERT_UNVERIFIED_STOP"
    if valid and receipt.get("phase") == "UNKNOWN":
        return "ALERT_RUNTIME_UNKNOWN"
    if now < wake + start_grace and not valid:
        return "AWAIT_WAKE"
    if state == "stopped":
        return "ALERT_MISSED_WAKE_OR_UNVERIFIED_STOP"
    if not valid or now - seen > start_grace:
        return "ALERT_HEARTBEAT_MISSING"
    if state == "stopping":
        return "ALERT_UNVERIFIED_STOP"
    if receipt.get("phase") not in {"STARTING", "AWAIT_INTERVAL", "RUNNING", "DRAINING"}:
        return "ALERT_RUNTIME_UNKNOWN"
    return "OBSERVED_RUNTIME"


def handler(event, context):
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    config = Config(connect_timeout=3, read_timeout=4, retries={"total_max_attempts": 2})
    instance_id = os.environ["INSTANCE_ID"]
    status = "ALERT_OBSERVER_UNKNOWN"
    try:
        ec2 = boto3.client("ec2", config=config)
        objects = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"]
        instances = [i for r in objects for i in r["Instances"]]
        if len(instances) != 1 or instances[0]["InstanceId"] != instance_id:
            raise ValueError("Unverified instance")
        state = instances[0]["State"]["Name"]
        s3 = boto3.client("s3", config=config)
        try:
            obj = s3.get_object(Bucket=os.environ["BUCKET"], Key=os.environ["KEY"],
                                ExpectedBucketOwner=os.environ["ACCOUNT"])
            with obj["Body"] as body:
                data = body.read(16385)
            if len(data) > 16384:
                raise ValueError("Oversized heartbeat")
            receipt, modified = json.loads(data), obj["LastModified"]
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {"NoSuchKey", "AccessDenied", "404"}:
                raise
            receipt, modified = None, None
        status = classify(datetime.now(UTC), instance_id, state, receipt, modified,
                          wake_minute=int(os.environ["WAKE_MINUTE"]),
                          max_minutes=int(os.environ["MAX_MINUTES"]),
                          manifest_sha256=os.environ["MANIFEST_SHA256"])
    except Exception:
        # No tokens or raw exceptions in external logs.
        pass
    print(json.dumps({"instance_id": instance_id, "status": status}))
    boto3.client("cloudwatch", config=config).put_metric_data(
        Namespace="NYCV2/CloudRuntime",
        MetricData=[{"MetricName": "WatchdogFault", "Dimensions": [{"Name": "InstanceId", "Value": instance_id}],
                     "Value": int(status.startswith("ALERT_")), "Unit": "Count"}])
    return {"status": status}
