"""Read-only operator review of independently collected rollback evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from runtime_guard import rollback_decision

FLAGS = ("cloud_fenced", "original_restore_verified", "latest_restore_verified",
         "reconciled", "no_pending_or_owner", "vps_and_external_effects_verified")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate evidence field")
        result[key] = value
    return result


def review(raw, expected_sha256):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Invalid independently retained digest")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Evidence digest mismatch")
    data = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(data, dict) or set(data) != set(FLAGS) | {"cloud_write_status"}:
        raise ValueError("Unexpected or missing evidence fields")
    if any(type(data[key]) is not bool for key in FLAGS):
        raise ValueError("Evidence flags must be JSON booleans")
    return rollback_decision(**data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        decision = review(args.evidence.read_bytes(), args.expected_sha256)
    except (OSError, ValueError, TypeError):
        print("BLOCK_INVALID_EVIDENCE; NO_AUTHORIZATION")
        return 2
    print(decision + "; NO_AUTHORIZATION")
    return 0 if decision in {"REVIEW_ORIGINAL_RESTORE", "REVIEW_LATEST_RESTORE"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
