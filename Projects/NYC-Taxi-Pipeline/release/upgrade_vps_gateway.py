#!/usr/bin/python3 -I
"""Explicit C2.3 -> C2.4 admin upgrade; no Docker, serving restart or state write."""
import fcntl
import hashlib
import os
import stat
import sys
import tempfile
from pathlib import Path

LIB = Path("/usr/local/libexec/nyc-v2-serving-release")
STATE = Path("/var/lib/nyc-v2-serving-release")
OLD_ENGINE_SHA256 = "a94b9980befd0f0f22591cf9e4c71bbc86c19fc956af48f280dec3710c7b9f47"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def trusted(path, directory=False):
    for item in (path, *path.parents):
        info = item.lstat()
        require(info.st_uid == 0 and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH),
                f"Unsafe owner or permissions: {item}")
        require(stat.S_ISDIR(info.st_mode) if item != path or directory else stat.S_ISREG(info.st_mode),
                f"Unexpected path type: {item}")


def normalized(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe file: {path}")
    return path.read_bytes().replace(b"\r\n", b"\n")


def write_atomic(path, data, mode):
    fd, temp = tempfile.mkstemp(prefix=".c2-4-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        Path(temp).unlink(missing_ok=True)


def upgrade(stage):
    require(os.geteuid() == 0, "Run explicitly as VPS administrator")
    for path in (LIB, STATE):
        trusted(path, directory=True)
    engine, gateway = LIB / "deploy_serving.py", LIB / "vps_gateway.py"
    for path in (engine, gateway, STATE / "deploy.lock"):
        trusted(path)
    candidate = normalized(stage / engine.name)
    candidate_gateway = normalized(stage / gateway.name)
    compile(candidate, engine.name, "exec")
    compile(candidate_gateway, gateway.name, "exec")
    require(normalized(gateway) == candidate_gateway, "Installed gateway entrypoint differs; review manually")
    fd = os.open(STATE / "deploy.lock", os.O_RDWR | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Deployment active; stop upgrade") from exc
        pending = STATE / "pending.json"
        require(not pending.exists() and not pending.is_symlink(),
                "Unresolved deployment journal; recover before upgrade")
        old = normalized(engine)
        if old == candidate:
            print("C2.4 gateway engine already installed; no change.")
            return
        require(hashlib.sha256(old).hexdigest() == OLD_ENGINE_SHA256,
                "Installed release engine is not the verified C2.3 baseline")
        backup = LIB / "deploy_serving.c2-3.backup"
        if backup.exists() or backup.is_symlink():
            trusted(backup)
            require(normalized(backup) == old, "Existing backup differs; review manually")
        else:
            write_atomic(backup, old, 0o600)
        write_atomic(engine, candidate, 0o644)
        require(normalized(engine) == candidate, "Installed engine verification failed")
        print("PASS: C2.4 gateway engine upgraded; C2.3 backup retained.")
        print("Engine SHA256:", hashlib.sha256(candidate).hexdigest())
        print("Containers, Compose, credentials, deployment state and scheduler unchanged.")
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Usage: sudo python3 -I upgrade_vps_gateway.py STAGED_DIRECTORY")
        upgrade(Path(sys.argv[1]))
    except Exception as exc:
        print(f"Upgrade stopped: {exc}", file=sys.stderr)
        sys.exit(1)
