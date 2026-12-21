"""Operator-authorized SSH transport for the existing refresh delivery protocol.

Trusted producer and cache-host account only. Wire requests never contain a
filesystem destination or command; remote paths come from operator configuration.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from scripts import refresh_remote_publisher as publisher
from scripts import serving_cache_store as cache_store
from scripts.refresh_delivery_reservation import DeliveryReservation, read_reservation
from scripts.refresh_delivery_verifier import observe_cache
from scripts.refresh_recovery import CacheObservation, ObservationStatus
from scripts.refresh_state import (
    CommittedWatermark,
    DeliveryIdentity,
    RefreshStateError,
    _record_from_dict,
    _record_to_dict,
)
from scripts.serving_snapshot_integrity import (
    PART_PATTERN,
    TABLES,
    json_bytes,
    scan_parts,
)

HEADER_LIMIT = 16 * 1024 * 1024
RESPONSE_LIMIT = 64 * 1024
CHUNK = 1024 * 1024


def _require(condition, message):
    if not condition:
        raise RefreshStateError(message)


def _header(value):
    data = json_bytes(value)
    _require(len(data) <= HEADER_LIMIT, "SSH request header too large")
    return data


def _read_header(stream, limit=HEADER_LIMIT):
    raw = stream.readline(limit + 1)
    _require(len(raw) <= limit and raw.endswith(b"\n"), "Incomplete SSH frame")
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise RefreshStateError("Invalid SSH frame JSON") from exc
    _require(
        type(value) is dict and json_bytes(value) == raw,
        "Non-canonical SSH frame",
    )
    _require(
        type(value.get("version")) is int and value["version"] == 1,
        "Unsupported SSH frame version",
    )
    return value


def _fields(value, names):
    _require(type(value) is dict and set(value) == set(names), "Invalid SSH fields")


def _finish(stream):
    _require(stream.read(1) == b"", "Unexpected trailing SSH payload")


def _copy_exact(source, destination, size):
    remaining = size
    while remaining:
        data = source.read(min(remaining, CHUNK))
        _require(bool(data), "Interrupted SSH transfer")
        destination.write(data)
        remaining -= len(data)


def _inventory(files, max_bytes):
    _require(type(max_bytes) is int and max_bytes > 0, "Invalid SSH byte limit")
    _require(type(files) is list and bool(files), "Missing SSH file inventory")
    seen = set()
    total = 0
    for item in files:
        _fields(item, ("table", "name", "size_bytes"))
        table, name, size = item["table"], item["name"], item["size_bytes"]
        _require(
            isinstance(table, str)
            and table in TABLES
            and isinstance(name, str)
            and PART_PATTERN.fullmatch(name)
            and type(size) is int
            and size > 0,
            "Unsafe SSH file inventory",
        )
        key = (table, name)
        _require(key not in seen, "Duplicate SSH file")
        seen.add(key)
        total += size
        _require(total <= max_bytes, "SSH payload exceeds configured limit")
    _require({table for table, _ in seen} == set(TABLES), "Missing SSH tables")
    return files


def _identity(value):
    return DeliveryIdentity.from_active_pointer(value)


def receive(stream, cache_root, *, max_bytes):
    """Read one complete bounded request, then call the existing cache publisher."""
    root = Path(cache_root)
    _require(root.is_dir() and not root.is_symlink(), "Missing or unsafe cache root")
    _require(type(max_bytes) is int and max_bytes > 0, "Invalid SSH byte limit")
    request = _read_header(stream)
    operation = request.get("operation")
    if operation == "observe":
        _fields(request, ("version", "operation"))
        _finish(stream)
        with cache_store._publish_lock(root):
            _require(read_reservation(root) is None, "Delivery reservation exists")
            observed = observe_cache(root)
        return {
            "version": 1,
            "operation": operation,
            "status": observed.status.value,
            "identity": (
                observed.identity.as_active_pointer() if observed.identity else None
            ),
        }
    if operation == "acknowledge":
        _fields(request, ("version", "operation", "committed"))
        _finish(stream)
        committed = _record_from_dict(request["committed"], committed=True)
        _require(
            _record_to_dict(committed) == request["committed"],
            "Non-canonical committed evidence",
        )
        actual = publisher.acknowledge_remote(root, committed)
    elif operation == "publish":
        _fields(
            request,
            (
                "version",
                "operation",
                "candidate_id",
                "expected",
                "predecessor",
                "manifest",
                "publication",
                "reconciliation",
                "files",
            ),
        )
        expected = _identity(request["expected"])
        predecessor = (
            None
            if request["predecessor"] is None
            else _identity(request["predecessor"])
        )
        DeliveryReservation(
            request["candidate_id"],
            expected.activation_id,
            predecessor.activation_id if predecessor else None,
        )
        try:
            manifest = base64.b64decode(request["manifest"], validate=True)
        except (ValueError, TypeError) as exc:
            raise RefreshStateError("Invalid SSH manifest encoding") from exc
        _require(
            hashlib.sha256(manifest).hexdigest() == expected.manifest_sha256,
            "SSH manifest digest mismatch",
        )
        files = _inventory(request["files"], max_bytes)
        # Isolated temporary source; the existing cache store alone owns releases/.
        staging = root / "staging"
        cache_store._ensure_directory(staging)
        with tempfile.TemporaryDirectory(prefix="ssh-", dir=staging) as directory:
            source = Path(directory) / expected.gold_release_id
            source.mkdir()
            for table in TABLES:
                (source / table).mkdir()
            for item in files:
                with (source / item["table"] / item["name"]).open("xb") as target:
                    _copy_exact(stream, target, item["size_bytes"])
            _finish(stream)
            actual = publisher.publish_remote_bound(
                root,
                source,
                manifest,
                request["publication"],
                request["reconciliation"],
                candidate_id=request["candidate_id"],
                expected=expected,
                predecessor=predecessor,
            )
    else:
        raise RefreshStateError("Unknown SSH operation")
    _require(isinstance(actual, DeliveryIdentity), "Invalid cache-host response")
    return {
        "version": 1,
        "operation": operation,
        "identity": actual.as_active_pointer(),
    }


@dataclass(frozen=True)
class SSHTransport:
    host: str
    user: str
    known_hosts: Path
    identity_file: Path
    remote_project: str
    remote_python: str
    cache_root: str
    max_bytes: int
    port: int = 22
    timeout: int = 900
    use_agent: bool = True

    @classmethod
    def from_environment(cls, environment=None):
        """Read operator-provided runtime configuration, never at DAG import."""
        env = os.environ if environment is None else environment
        prefix = "NYC_V2_DELIVERY_"

        def required(name):
            value = env.get(prefix + name, "")
            _require(
                isinstance(value, str) and bool(value) and value == value.strip(),
                f"Missing or invalid {prefix}{name}",
            )
            return value

        def positive_integer(name, default=None):
            value = env.get(prefix + name, default)
            _require(
                isinstance(value, str) and re.fullmatch(r"[0-9]+", value) is not None,
                f"Missing or invalid {prefix}{name}",
            )
            number = int(value)
            _require(number > 0, f"Invalid {prefix}{name}")
            return number

        port = positive_integer("PORT", "22")
        _require(port <= 65535, f"Invalid {prefix}PORT")

        use_agent = env.get(prefix + "USE_AGENT", "true")
        _require(use_agent in ("true", "false"), "Invalid SSH use-agent setting")
        return cls(
            host=required("HOST"),
            user=required("USER"),
            known_hosts=Path(required("KNOWN_HOSTS")),
            identity_file=Path(required("IDENTITY_FILE")),
            remote_project=required("REMOTE_PROJECT"),
            remote_python=required("REMOTE_PYTHON"),
            cache_root=required("CACHE_ROOT"),
            max_bytes=positive_integer("MAX_BYTES"),
            port=port,
            timeout=positive_integer("TIMEOUT", "900"),
            use_agent=use_agent == "true",
        )

    def command(self):
        # This deployment uses IPv4 or a DNS hostname, not arbitrary SSH aliases.
        _require(
            isinstance(self.host, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", self.host),
            "Invalid SSH host",
        )
        _require(
            isinstance(self.user, str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", self.user),
            "Invalid SSH user",
        )
        _require(type(self.port) is int and 0 < self.port <= 65535, "Invalid SSH port")
        _require(type(self.timeout) is int and self.timeout > 0, "Invalid SSH timeout")
        _require(type(self.use_agent) is bool, "Invalid SSH agent setting")
        _require(
            type(self.max_bytes) is int and self.max_bytes > 0, "Invalid SSH byte limit"
        )
        for value in (self.remote_project, self.remote_python, self.cache_root):
            _require(
                isinstance(value, str)
                and PurePosixPath(value).is_absolute()
                and value != "/"
                and "\x00" not in value
                and "\n" not in value,
                "Expected absolute remote operator path",
            )
        known = Path(self.known_hosts).expanduser().resolve(strict=True)
        key = Path(self.identity_file).expanduser().resolve(strict=True)
        _require(known.is_file() and key.is_file(), "Missing SSH trust or key file")
        # OpenSSH expands configuration tokens; keep the known_hosts path literal.
        _require(
            not any(c.isspace() or c in '%$"\\' for c in str(known)),
            "Unsafe known_hosts path; use a literal path under ~/.ssh",
        )
        receiver = [
            self.remote_python,
            "-m",
            "scripts.refresh_ssh_transport",
            "receive",
            "--cache-root",
            self.cache_root,
            "--max-bytes",
            str(self.max_bytes),
        ]
        remote = (
            "cd "
            + shlex.quote(self.remote_project)
            + " && exec "
            + shlex.join(receiver)
        )
        return [
            "ssh",
            "-F",
            "/dev/null",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "PreferredAuthentications=publickey",
            "-o",
            "UpdateHostKeys=no",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"UserKnownHostsFile={known}",
            "-o",
            "GlobalKnownHostsFile=/dev/null",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "IdentityAgent=SSH_AUTH_SOCK" if self.use_agent else "IdentityAgent=none",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-i",
            str(key),
            "-p",
            str(self.port),
            f"{self.user}@{self.host}",
            remote,
        ]

    def _exchange(self, request, write_payload=None):
        # Spool to a private unnamed temporary file, not RAM. subprocess.run
        # can then enforce a whole-command timeout even during a blocked write.
        command = self.command()
        with tempfile.TemporaryFile() as outgoing, tempfile.TemporaryFile() as incoming:
            outgoing.write(_header(request))
            if write_payload is not None:
                write_payload(outgoing)
            outgoing.seek(0)
            try:
                result = subprocess.run(
                    command,
                    stdin=outgoing,
                    stdout=incoming,
                    timeout=self.timeout,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise RefreshStateError(
                    "SSH delivery response unavailable; reconcile before retry"
                ) from exc
            _require(
                result.returncode == 0,
                f"SSH receiver failed (exit {result.returncode}); reconcile before retry",
            )
            incoming.seek(0)
            response = _read_header(incoming, RESPONSE_LIMIT)
            _finish(incoming)
        _require(
            response.get("operation") == request["operation"],
            "Wrong SSH response operation",
        )
        return response

    def publish(
        self,
        source_dir,
        manifest_bytes,
        publication,
        reconciliation,
        *,
        candidate_id,
        expected,
        predecessor,
    ):
        _require(
            isinstance(expected, DeliveryIdentity)
            and (predecessor is None or isinstance(predecessor, DeliveryIdentity)),
            "Invalid SSH delivery identity",
        )
        source = Path(source_dir)
        _require(
            source.is_dir()
            and not source.is_symlink()
            and source.name == expected.gold_release_id,
            "Unsafe SSH source release",
        )
        files = _inventory(
            [
                {"table": table, "name": item["name"], "size_bytes": item["size_bytes"]}
                for table in TABLES
                for item in scan_parts(source, table)
            ],
            self.max_bytes,
        )
        request = {
            "version": 1,
            "operation": "publish",
            "candidate_id": candidate_id,
            "expected": expected.as_active_pointer(),
            "predecessor": predecessor.as_active_pointer() if predecessor else None,
            "manifest": base64.b64encode(manifest_bytes).decode("ascii"),
            "publication": publication,
            "reconciliation": reconciliation,
            "files": files,
        }

        def write_payload(stream):
            for item in files:
                path = source / item["table"] / item["name"]
                _require(
                    not path.is_symlink() and path.is_file(), "Unsafe SSH source part"
                )
                with path.open("rb") as part:
                    _copy_exact(part, stream, item["size_bytes"])
                    _finish(part)

        response = self._exchange(request, write_payload)
        _fields(response, ("version", "operation", "identity"))
        actual = _identity(response["identity"])
        _require(actual == expected, "SSH publication identity mismatch")
        return actual

    def acknowledge(self, committed):
        _require(
            isinstance(committed, CommittedWatermark), "Committed watermark required"
        )
        response = self._exchange(
            {
                "version": 1,
                "operation": "acknowledge",
                "committed": _record_to_dict(committed),
            }
        )
        _fields(response, ("version", "operation", "identity"))
        actual = _identity(response["identity"])
        _require(actual == committed.delivery, "SSH acknowledgment identity mismatch")
        return actual

    def observe(self):
        response = self._exchange({"version": 1, "operation": "observe"})
        _fields(response, ("version", "operation", "status", "identity"))
        return CacheObservation(
            ObservationStatus(response["status"]),
            (
                _identity(response["identity"])
                if response["identity"] is not None
                else None
            ),
        )

    def bind_initial(self, store, expected):
        """Explicit adoption of a reviewed, currently unreserved historical cache."""
        _require(
            isinstance(expected, DeliveryIdentity), "Reviewed cache identity required"
        )
        state = store.load()
        observed = self.observe()
        _require(
            observed.status is ObservationStatus.VERIFIED
            and observed.identity == expected,
            "Historical cache identity changed",
        )
        return store.bind_initial_predecessor(
            expected, expected_revision=state.revision
        )

    def deliver(self, store, **kwargs):
        return publisher.deliver_candidate(
            store,
            **kwargs,
            publish=self.publish,
            acknowledge=self.acknowledge,
        )


def _producer_arguments(parser):
    parser.add_argument("--host", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--known-hosts", required=True, type=Path)
    parser.add_argument("--identity-file", required=True, type=Path)
    parser.add_argument("--remote-project", required=True)
    parser.add_argument("--remote-python", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--max-bytes", required=True, type=int)
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--timeout", type=int, default=900)


def main(argv=None):
    """Explicit operator commands. No scheduler or infrastructure side effects."""
    from scripts.refresh_state_store import RefreshStateStore

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    receiver = commands.add_parser("receive")
    receiver.add_argument("--cache-root", required=True, type=Path)
    receiver.add_argument("--max-bytes", required=True, type=int)
    _producer_arguments(commands.add_parser("observe"))
    bind = commands.add_parser("bind-initial")
    _producer_arguments(bind)
    bind.add_argument("--state-dir", required=True, type=Path)
    bind.add_argument("--observed-file", required=True, type=Path)
    deliver = commands.add_parser("deliver")
    _producer_arguments(deliver)
    deliver.add_argument("--state-dir", required=True, type=Path)
    deliver.add_argument("--candidate-id", required=True)
    deliver.add_argument("--evidence-dir", type=Path)
    deliver.add_argument("--source-dir", type=Path)
    deliver.add_argument("--manifest-file", type=Path)
    deliver.add_argument("--publication-file", type=Path)
    deliver.add_argument("--reconciliation-file", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.operation == "receive":
            result = receive(
                sys.stdin.buffer, args.cache_root, max_bytes=args.max_bytes
            )
        else:
            transport = SSHTransport(
                **{
                    name: getattr(args, name)
                    for name in SSHTransport.__dataclass_fields__
                }
            )
            if args.operation == "observe":
                observation = transport.observe()
                result = {
                    "status": observation.status.value,
                    "identity": (
                        observation.identity.as_active_pointer()
                        if observation.identity
                        else None
                    ),
                }
            elif args.operation == "bind-initial":
                reviewed = json.loads(args.observed_file.read_bytes())
                _fields(reviewed, ("status", "identity"))
                _require(
                    reviewed["status"] == ObservationStatus.VERIFIED.value,
                    "Historical cache must first be verified and reviewed",
                )
                state = transport.bind_initial(
                    RefreshStateStore(args.state_dir),
                    _identity(reviewed["identity"]),
                )
                result = {
                    "revision": state.revision,
                    "initial_predecessor": state.initial_predecessor.as_active_pointer(),
                }
            else:
                store = RefreshStateStore(args.state_dir)
                state = store.load()
                committed = state.committed
                if (
                    committed is not None
                    and committed.candidate_id == args.candidate_id
                ):
                    manifest = publication = reconciliation = None
                else:
                    _require(
                        all(
                            (
                                args.source_dir,
                                args.evidence_dir,
                                args.manifest_file,
                                args.publication_file,
                                args.reconciliation_file,
                            )
                        ),
                        "Pending delivery requires all local evidence paths",
                    )
                    manifest = args.manifest_file.read_bytes()
                    publication = json.loads(args.publication_file.read_bytes())
                    reconciliation = json.loads(args.reconciliation_file.read_bytes())
                state = transport.deliver(
                    store,
                    candidate_id=args.candidate_id,
                    source_dir=args.source_dir,
                    evidence_directory=args.evidence_dir,
                    manifest_bytes=manifest,
                    publication=publication,
                    reconciliation=reconciliation,
                )
                result = {
                    "revision": state.revision,
                    "candidate_id": state.committed.candidate_id,
                    "identity": state.committed.delivery.as_active_pointer(),
                }
        sys.stdout.buffer.write(json_bytes(result))
        sys.stdout.buffer.flush()
    except Exception as exc:
        # Keep stdout exclusively for successful protocol responses. Private
        # diagnostics go to the authenticated operator, never the public API.
        print(
            f"Refresh SSH operation: {type(exc).__name__}: {str(exc)[:500]}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
