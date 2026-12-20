"""Offline byte-preserving control-volume copy. Run only with all writers stopped."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

from scripts.refresh_state import state_from_dict
from scripts.refresh_state_store import (
    MAX_STATE_BYTES,
    _fsync_directory,
    _reject_constant,
    _unique_pairs,
)


def inventory(root: Path) -> dict[str, str | None]:
    """Record every directory and every regular file, including stable locks."""
    result = {}
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Unsafe control directory: {root}")

    def visit(directory):
        for path in sorted(directory.iterdir()):
            name = str(path.relative_to(root))
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                result[name] = None
                visit(path)
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                raise ValueError(f"Unexpected control entry: {name}")

    visit(root)
    return result


def inventory_digest(entries):
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def copy_control(source, target, *, revision, state_digest, tree_digest, uid, gid):
    before = inventory(source)
    if inventory_digest(before) != tree_digest:
        raise ValueError("Source control tree changed since worker readback")
    if inventory(target):
        raise ValueError("Target control volume is not empty; stop for recovery")
    if (source / ".control-volume-migrated").exists():
        raise ValueError("Source is already migrated")
    if before.get("refresh/refresh_state.json") != state_digest:
        raise ValueError("Source state changed since worker readback")
    if (
        before.get("refresh/.refresh_state.lock") is None
        or "run_evidence" not in before
        or before["run_evidence"] is not None
    ):
        raise ValueError("Missing refresh lock or run evidence directory")
    with (source / "refresh/refresh_state.json").open("rb") as stream:
        raw = stream.read(MAX_STATE_BYTES + 1)
    if len(raw) > MAX_STATE_BYTES:
        raise ValueError("State exceeds maximum size")
    state = state_from_dict(
        json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    )
    if state.revision != revision or state.pending is not None or state.committed is None:
        raise ValueError("Expected committed revision without a pending candidate")

    # WSL bind mounts may expose synthetic ownership/modes. Set restrictive
    # native Linux permissions for the verified common Airflow runtime identity.
    for name, digest in before.items():
        dest = target / name
        if digest is None:
            dest.mkdir(mode=0o700)
            os.chown(dest, uid, gid)
            dest.chmod(0o700)
        else:
            with (source / name).open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
                os.fchown(dst.fileno(), uid, gid)
                os.fchmod(dst.fileno(), 0o600)
                dst.flush()
                os.fsync(dst.fileno())
    os.chown(target, uid, gid)
    target.chmod(0o700)
    for name, digest in reversed(list(before.items())):
        if digest is None:
            _fsync_directory(target / name)
    _fsync_directory(target)
    if inventory(source) != before or inventory(target) != before:
        raise ValueError("Control copy integrity check failed; keep source intact")
    print(
        f"Verified {sum(d is not None for d in before.values())} files; "
        f"revision={state.revision}; candidate={state.committed.candidate_id}; "
        f"state_sha256={state_digest}; tree_sha256={tree_digest}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--revision", type=int, required=True)
    parser.add_argument("--state-digest", required=True)
    parser.add_argument("--tree-digest", required=True)
    parser.add_argument("--uid", type=int, required=True)
    parser.add_argument("--gid", type=int, required=True)
    args = parser.parse_args()
    copy_control(
        args.source, args.target, revision=args.revision,
        state_digest=args.state_digest, tree_digest=args.tree_digest,
        uid=args.uid, gid=args.gid,
    )


if __name__ == "__main__":
    main()
