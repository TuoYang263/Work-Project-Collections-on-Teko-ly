"""Explicit renewable source selection, shared by SDK and Terraform.

The default preserves the reviewed external credential-process mode.
EC2 mode permits IMDSv2 only; no static/ambient credential fallback.
"""
import os

EXTERNAL = "external"
INSTANCE = "ec2-instance"
MODE_ENV = "NYC_V2_AWS_SOURCE_MODE"
METADATA_ENDPOINT = "AWS_EC2_METADATA_SERVICE_ENDPOINT"


def source_mode(env=None):
    env = os.environ if env is None else env
    mode = env.get(MODE_ENV, EXTERNAL)
    if mode not in (EXTERNAL, INSTANCE):
        raise RuntimeError("Unknown AWS source mode")
    if mode == INSTANCE:
        if (
            env.get("AWS_EC2_METADATA_DISABLED") != "false"
            or env.get("AWS_EC2_METADATA_V1_DISABLED") != "true"
            or any(
                value and name.startswith(METADATA_ENDPOINT)
                for name, value in env.items()
            )
        ):
            raise RuntimeError("EC2 source requires standard IMDSv2 endpoint")
    elif env.get("AWS_EC2_METADATA_DISABLED", "true") != "true":
        raise RuntimeError("External source must disable instance metadata")
    return mode


def terraform_metadata_environment(env=None):
    mode = source_mode(env)
    if mode == INSTANCE:
        return {
            "AWS_EC2_METADATA_DISABLED": "false",
            "AWS_EC2_METADATA_V1_DISABLED": "true",
        }
    return {"AWS_EC2_METADATA_DISABLED": "true"}
