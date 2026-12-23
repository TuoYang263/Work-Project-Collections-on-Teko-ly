#!/usr/bin/python3 -I
"""Fixed VPS endpoint. Install as root; allow only this exact command via sudo.

The SSH user's JSON is data, never privileged executable source or host paths.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import stat
import sys
from pathlib import Path

# Isolated Python deliberately excludes the script directory; add only its
# administrator-installed directory. The production gateway checks ownership.
HERE = Path(__file__).absolute().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))

from deploy_serving import HEX64, SHA, Runtime, ReleaseError, digest, require, validate_manifest

INSTALL_DIR = Path("/usr/local/libexec/nyc-v2-serving-release")
CONFIG_DIR = Path("/etc/nyc-v2-serving-release")
STATE_DIR = Path("/var/lib/nyc-v2-serving-release")
MAX_REQUEST = 64 * 1024
ACTIONS = {
    "status": set(),
    "deploy": {"manifest", "expected_snapshot", "exercise"},
    "recover": {"commit"},
}


def gateway_fingerprint():
    return digest({name: hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for name in ("deploy_serving.py", "vps_gateway.py")})


def trusted_path(path, directory=False):
    """Reject symlinks, non-root ownership and non-root write access."""
    for item in (path, *path.parents):
        mode = item.lstat()
        require(mode.st_uid == 0 and not mode.st_mode & (stat.S_IWGRP | stat.S_IWOTH),
                f"Unsafe owner or permissions: {item}")
        require(stat.S_ISDIR(mode.st_mode) if item != path or directory else stat.S_ISREG(mode.st_mode),
                f"Unexpected path type: {item}")


def fixed_config():
    require(os.geteuid() == 0 and HERE == INSTALL_DIR, "Gateway must run from its root-owned install path")
    for path in (INSTALL_DIR, CONFIG_DIR, STATE_DIR):
        trusted_path(path, directory=True)
    for path in (HERE / "deploy_serving.py", HERE / "vps_gateway.py",
                 CONFIG_DIR / "docker-compose.serving.yaml", CONFIG_DIR / "serving.env",
                 CONFIG_DIR / "public_url"):
        trusted_path(path)
    for path in STATE_DIR.iterdir():
        trusted_path(path)
    return {
        "project_name": "nyc-v2-serving",
        "project_dir": str(CONFIG_DIR),
        "env_file": str(CONFIG_DIR / "serving.env"),
        "state_dir": str(STATE_DIR),
        "public_url": (CONFIG_DIR / "public_url").read_text().strip(),
    }


def parse_request(raw, fingerprint):
    require(len(raw) <= MAX_REQUEST, "Request too large")
    request = json.loads(raw)
    require(isinstance(request, dict), "Expected JSON object")
    action = request.get("action")
    require(isinstance(action, str) and action in ACTIONS, "Unsupported gateway action")
    require(set(request) == {"action", "gateway_sha256", "compose_sha256"} | ACTIONS[action],
            "Unexpected or missing gateway request fields")
    require(request["gateway_sha256"] == fingerprint, "Installed VPS gateway version differs from CLI")
    require(isinstance(request["compose_sha256"], str) and HEX64.fullmatch(request["compose_sha256"]),
            "Invalid Compose fingerprint")
    if action == "deploy":
        require(isinstance(request["manifest"], dict), "Invalid manifest")
        validate_manifest(request["manifest"])
        require(isinstance(request["expected_snapshot"], str) and HEX64.fullmatch(request["expected_snapshot"]),
                "Invalid deployment snapshot")
        require(type(request["exercise"]) is bool, "Invalid rollback exercise flag")
    elif action == "recover":
        require(isinstance(request["commit"], str) and SHA.fullmatch(request["commit"]), "Invalid recovery commit")
    return request


def interrupt(signum, _frame):
    raise ReleaseError(f"Interrupted by signal {signum}")


def main():
    try:
        require(len(sys.argv) == 1, "Gateway accepts only JSON on stdin")
        config = fixed_config()
        # Do not let SSH/sudo caller environment select a Docker daemon,
        # Compose project, executable path, Python or registry credentials.
        os.environ.clear()
        os.environ.update({"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root",
                           "DOCKER_CONFIG": "/root/.docker", "DOCKER_HOST": "unix:///var/run/docker.sock",
                           "LANG": "C.UTF-8"})
        os.chdir(CONFIG_DIR)
        os.umask(0o077)
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(signum, interrupt)
        request = parse_request(sys.stdin.buffer.read(MAX_REQUEST + 1), gateway_fingerprint())
        action = request["action"]
        runtime = Runtime(config, request["compose_sha256"])
        if action == "status":
            result = runtime.snapshot()
        elif action == "deploy":
            result = runtime.deploy(request["manifest"], request["expected_snapshot"], request["exercise"])
        else:
            result = runtime.recover(request["commit"])
        print(json.dumps(result), flush=True)
        return 0 if action != "deploy" or result.get("outcome") in {"success", "no_change"} else 1
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
