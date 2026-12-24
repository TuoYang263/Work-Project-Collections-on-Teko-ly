"""C4 migration evidence only: seal a staged backup and check an isolated restore.

Never reads live containers, starts services, provisions AWS, or grants launch
authority. Run on a private native Linux encrypted filesystem after an
independently proven quiescence boundary. No credentials in the staging tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

from scripts.migrate_control_volume import inventory, inventory_digest
from scripts.refresh_state import DeliveryIdentity, state_from_dict
from scripts.refresh_state_store import MAX_STATE_BYTES, _fsync_directory, _reject_constant, _unique_pairs

MANIFEST = "migration-manifest.json"
TREES = ("data", "logs", "historical_logs")
DB = "db"
DB_FILES = {"airflow.dump", "schema.sql", "fingerprint.jsonl"}
RESTORE_DB_FILES = {"schema.sql", "fingerprint.jsonl"}
REQUIRED_TABLES = {"alembic_version", "dag", "dag_run", "task_instance"}
HEX = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def private_root(path):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path and path.is_dir(), "Unsafe staging root")
    s = path.stat()
    require(s.st_uid == os.geteuid() and stat.S_IMODE(s.st_mode) == 0o700,
            "Staging root must be owned by operator, mode 0700")
    return path


def entry(path):
    s = path.lstat()
    mode = stat.S_IMODE(s.st_mode)
    require(not mode & 0o7000, "Special permission bits not supported")
    row = {"uid": s.st_uid, "gid": s.st_gid, "mode": mode}
    if stat.S_ISDIR(s.st_mode):
        return dict(row, kind="dir")
    require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, "Nonregular or linked file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        opened = os.fstat(f.fileno())
        require(stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1
                and opened == s, "File changed before hashing")
        sha = hashlib.file_digest(f, "sha256").hexdigest()
        after = os.fstat(f.fileno())
        # atime can change on read; compare durable identity and modification.
        key = lambda t: (t.st_dev, t.st_ino, t.st_size, t.st_mode, t.st_uid,
                         t.st_gid, t.st_nlink, t.st_mtime_ns, t.st_ctime_ns)
        require(key(opened) == key(after) == key(path.lstat()), "File changed during hashing")
    return dict(row, kind="file", size=s.st_size, sha256=sha)


def scan(root, names, *, exclude=()):
    rows = {}
    def visit(path):
        name = path.relative_to(root).as_posix()
        if name in exclude:
            return
        require(not path.name.startswith("control.pre-volume-")
                and path.name not in {".control-volume-migrated", ".env", ".aws", ".ssh",
                                      "credentials", "id_ed25519", "id_rsa"},
                "Old migration tree or credential path; review source inventory")
        row = rows[name] = entry(path)
        if row["kind"] == "dir":
            for child in sorted(path.iterdir()):
                visit(child)
            require(entry(path) == row, "Directory metadata changed")
    for name in sorted(names):
        visit(root / name)
    return rows


def data_entries(rows):
    return {name: row for name, row in rows.items() if name.split("/")[0] in TREES}


def source_tree_sha256(rows):
    return digest(json_bytes(data_entries(rows)))


def require_data_layout(rows):
    for name in (*TREES, "data/control", "data/control/refresh",
                 "data/control/run_evidence", "data/delta",
                 "historical_logs/scheduler", "historical_logs/dag-processor"):
        require(rows.get(name, {}).get("kind") == "dir", "Required migration directory missing")


def retired_names(names):
    require(len(set(names)) == len(names) and all(
        isinstance(n, str) and re.fullmatch(r"data/control\.pre-volume-[A-Za-z0-9._-]+", n)
        for n in names), "Only exact reviewed retired control directories may be excluded")
    return sorted(names)


def observe_source(root, exclusions=()):
    # Source may be read-only mounted under a synthetic parent. Require an
    # exact canonical view; the caller separately proves all writers stopped.
    root = Path(root).absolute()
    require(root.resolve(strict=True) == root and root.is_dir(), "Unsafe source view")
    require({p.name for p in root.iterdir()} == set(TREES), "Unexpected source view")
    exclusions = retired_names(exclusions)
    for name in exclusions:
        path = root / name
        require(path.is_dir() and not path.is_symlink(),
                "Reviewed retired directory missing or unsafe")
    rows = scan(root, TREES, exclude=exclusions)
    require_data_layout(rows)
    return source_tree_sha256(rows)


def layout(root, *, sealed=False, restored=False):
    expected = set(TREES) | {DB} | ({MANIFEST} if sealed else set())
    require({p.name for p in root.iterdir()} == expected, "Unexpected or missing backup root entry")
    rows = scan(root, set(TREES) | {DB})
    require_data_layout(rows)
    require(rows[DB]["kind"] == "dir", "Missing DB evidence directory")
    expected_db = RESTORE_DB_FILES if restored else DB_FILES
    require({p.name for p in (root / DB).iterdir()} == expected_db, "Unexpected DB evidence layout")
    for name in expected_db:
        row = rows.get(f"db/{name}", {})
        require(row.get("kind") == "file" and row["size"] > 0, "Empty or invalid database evidence")
    if not restored:
        with (root / DB / "airflow.dump").open("rb") as f:
            require(f.read(5) == b"PGDMP", "Expected PostgreSQL custom-format logical dump")
    return rows


def control_identity(root, rows):
    control = root / "data/control"
    state_path = "refresh/refresh_state.json"
    hashes = inventory(control)
    require(hashes.get(state_path) is not None
            and hashes.get("refresh/.refresh_state.lock") is not None,
            "Missing authoritative state or lock")
    # Match the existing control-volume inventory contract to the general tree.
    projection = {name.removeprefix("data/control/"): row.get("sha256")
                  for name, row in rows.items() if name.startswith("data/control/")}
    require(hashes == projection, "Control content changed during inventory")
    for name in ("data/control", "data/control/refresh", "data/control/" + state_path,
                 "data/control/refresh/.refresh_state.lock"):
        require(not rows[name]["mode"] & 0o077, "Unsafe native control permissions")
    with (control / state_path).open("rb") as f:
        raw = f.read(MAX_STATE_BYTES + 1)
    require(len(raw) <= MAX_STATE_BYTES and digest(raw) == hashes[state_path],
            "Refresh state size or hash mismatch")
    state = state_from_dict(parse_json(raw))
    require(state.pending is None and state.effective_owner is None,
            "Pending candidate or execution owner requires reconciliation")
    identity = state.committed.delivery if state.committed else state.initial_predecessor
    require(identity is not None, "No committed or explicitly adopted VPS identity")
    return {"revision": state.revision, "state_sha256": hashes[state_path],
            "control_tree_sha256": inventory_digest(hashes),
            "candidate_id": state.committed.candidate_id if state.committed else None,
            "vps_pointer": identity.as_active_pointer()}


def fingerprint(path):
    records = {}
    for raw in path.read_bytes().splitlines():
        row = parse_json(raw)
        require(type(row) is dict, "Invalid database fingerprint row")
        kind = row.get("kind")
        if kind == "database":
            require(set(row) == {"kind", "name", "major", "encoding", "collation", "ctype"}
                    and row["name"] == "airflow" and type(row["major"]) is int
                    and row["major"] == 13
                    and all(isinstance(row[k], str) and row[k] for k in ("encoding", "collation", "ctype")),
                    "Unexpected database identity")
            key = (kind,)
        elif kind in {"table", "sequence"}:
            fields = {"kind", "schema", "name"} | (
                {"rows", "sha256"} if kind == "table" else {"last_value", "is_called"})
            require(set(row) == fields and all(isinstance(row[k], str) and row[k]
                                              for k in ("schema", "name")), "Invalid DB object")
            if kind == "table":
                require(type(row["rows"]) is int and row["rows"] >= 0
                        and isinstance(row["sha256"], str) and HEX.fullmatch(row["sha256"]),
                        "Invalid table fingerprint")
            else:
                require(type(row["last_value"]) is int and type(row["is_called"]) is bool,
                        "Invalid sequence fingerprint")
            key = (kind, row["schema"], row["name"])
        else:
            raise ValueError("Unsupported database object; review migration")
        require(key not in records, "Duplicate DB fingerprint object")
        records[key] = row
    require(("database",) in records and all(("table", "public", t) in records for t in REQUIRED_TABLES),
            "Required Airflow database tables missing")
    return records


def schema_digest(path):
    # Recent PostgreSQL clients may emit one randomized psql restriction pair.
    # Ignore only matching standalone generated meta-command lines; any other
    # SQL difference blocks acceptance. Use the same reviewed pg_dump version.
    raw = path.read_bytes()
    tokens = re.findall(rb"(?m)^\\(restrict|unrestrict) ([A-Za-z0-9]+)\r?$", raw)
    require(not tokens or (len(tokens) == 2 and tokens[0][0] == b"restrict"
                           and tokens[1] == (b"unrestrict", tokens[0][1])),
            "Unexpected schema restriction markers")
    if tokens:
        first = re.search(rb"(?m)^\\restrict [A-Za-z0-9]+\r?$", raw)
        last = re.search(rb"(?m)^\\unrestrict [A-Za-z0-9]+\r?$", raw)
        require(first.start() < raw.find(b"CREATE TABLE")
                and last.start() > raw.rfind(b"PostgreSQL database dump complete"),
                "Restriction markers are not at schema boundaries")
        raw = re.sub(rb"(?m)^\\(?:restrict|unrestrict) [A-Za-z0-9]+\r?\n", b"", raw)
    require(b"PostgreSQL database dump" in raw and b"CREATE TABLE" in raw
            and b"PostgreSQL database dump complete" in raw,
            "Expected complete pg_dump schema")
    return digest(raw)


def db_identity(root):
    records = fingerprint(root / "db/fingerprint.jsonl")
    return {"schema_sha256": schema_digest(root / "db/schema.sql"),
            "fingerprint_sha256": digest(json_bytes([records[k] for k in sorted(records)])),
            "tables": sum(k[0] == "table" for k in records),
            "sequences": sum(k[0] == "sequence" for k in records)}


def seal(root, *, revision, state_sha256, vps_pointer, source_commit, worker_image, policy_sha256, source_tree_digest, exclusions=()):
    root = private_root(root)
    exclusions = retired_names(exclusions)
    require(type(revision) is int and revision >= 0 and HEX.fullmatch(state_sha256)
            and COMMIT.fullmatch(source_commit) and re.fullmatch(r"sha256:[0-9a-f]{64}", worker_image)
            and HEX.fullmatch(policy_sha256) and HEX.fullmatch(source_tree_digest),
            "Invalid independently observed source identity")
    rows = layout(root)
    require(source_tree_sha256(rows) == source_tree_digest, "Staged tree differs from observed source")
    identity = control_identity(root, rows)
    require(identity["revision"] == revision and identity["state_sha256"] == state_sha256
            and identity["vps_pointer"] == DeliveryIdentity.from_active_pointer(vps_pointer).as_active_pointer(),
            "Backup differs from approved source revision or VPS pointer")
    database = db_identity(root)
    require(layout(root) == rows, "Staging changed during sealing")
    payload = {"schema": 1, "source_commit": source_commit, "worker_image": worker_image,
               "policy_sha256": policy_sha256, "source_tree_sha256": source_tree_digest,
               "retired_control_exclusions": exclusions, "control": identity,
               "database": database, "entries": rows}
    raw = json_bytes(payload)
    fd = os.open(root / MANIFEST, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(root)
    return digest(raw)


def verify_backup(root, expected_sha256):
    root = private_root(root)
    row = entry(root / MANIFEST)
    require(row["kind"] == "file" and row["mode"] == 0o600 and row["uid"] == os.geteuid(),
            "Private manifest required")
    raw = (root / MANIFEST).read_bytes()
    require(HEX.fullmatch(expected_sha256) and digest(raw) == expected_sha256 == row["sha256"],
            "Manifest differs from independently retained digest")
    manifest = parse_json(raw)
    require(type(manifest) is dict and set(manifest) == {"schema", "source_commit", "worker_image",
            "policy_sha256", "source_tree_sha256", "retired_control_exclusions", "control", "database", "entries"} and type(manifest["schema"]) is int and manifest["schema"] == 1,
            "Unsupported migration manifest")
    require(retired_names(manifest["retired_control_exclusions"]) == manifest["retired_control_exclusions"],
            "Invalid retired control exclusion record")
    rows = layout(root, sealed=True)
    require(rows == manifest["entries"] and source_tree_sha256(rows) == manifest["source_tree_sha256"]
            and control_identity(root, rows) == manifest["control"]
            and db_identity(root) == manifest["database"], "Backup content or metadata changed")
    return manifest


def verify_restore(backup, restored, expected_sha256):
    backup, restored = private_root(backup), private_root(restored)
    require(backup != restored and backup not in restored.parents and restored not in backup.parents,
            "Restore must be a separate staging root")
    manifest = verify_backup(backup, expected_sha256)
    rows = layout(restored, restored=True)
    require(data_entries(rows) == data_entries(manifest["entries"]), "Restored files or permissions differ")
    require(control_identity(restored, rows) == manifest["control"], "Restored control mismatch")
    require(db_identity(restored) == manifest["database"], "Restored database mismatch")
    require(layout(restored, restored=True) == rows, "Restore changed during verification")
    return {"manifest_sha256": expected_sha256, "revision": manifest["control"]["revision"],
            "file_count": sum(r["kind"] == "file" for r in data_entries(rows).values()),
            "tables": manifest["database"]["tables"], "sequences": manifest["database"]["sequences"],
            "status": "STAGED_RESTORE_EVIDENCE_MATCHES_NOT_LAUNCH_APPROVAL"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("seal")
    s.add_argument("backup", type=Path)
    s.add_argument("--revision", type=int, required=True)
    s.add_argument("--state-sha256", required=True)
    s.add_argument("--vps-pointer-file", type=Path, required=True)
    s.add_argument("--source-commit", required=True)
    s.add_argument("--worker-image", required=True)
    s.add_argument("--policy-sha256", required=True)
    s.add_argument("--source-tree-sha256", required=True)
    s.add_argument("--exclude-retired-control", action="append", default=[])
    source = sub.add_parser("source-tree")
    source.add_argument("source", type=Path)
    source.add_argument("--exclude-retired-control", action="append", default=[])
    for action in ("verify", "verify-restore"):
        p = sub.add_parser(action)
        p.add_argument("backup", type=Path)
        if action == "verify-restore":
            p.add_argument("restored", type=Path)
        p.add_argument("--manifest-sha256", required=True)
    a = parser.parse_args()
    if a.action == "seal":
        value = seal(a.backup, revision=a.revision, state_sha256=a.state_sha256,
                     vps_pointer=parse_json(a.vps_pointer_file.read_bytes()),
                     source_commit=a.source_commit, worker_image=a.worker_image,
                     policy_sha256=a.policy_sha256, source_tree_digest=a.source_tree_sha256, exclusions=a.exclude_retired_control)
        print("C4_MANIFEST_SHA256=" + value)
    elif a.action == "source-tree":
        print("C4_SOURCE_TREE_SHA256=" + observe_source(a.source, a.exclude_retired_control))
    elif a.action == "verify":
        verify_backup(a.backup, a.manifest_sha256)
        print("C4_STAGED_BACKUP_VERIFIED_NOT_LAUNCH_APPROVAL")
    else:
        print(json.dumps(verify_restore(a.backup, a.restored, a.manifest_sha256), sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never emit raw state, private paths, DB rows or unexpected exception text.
        print("C4_BACKUP_BLOCKED=" + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
