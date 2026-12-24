# C4 operator rollback review

This operator-side CLI is a read-only planning gate, not an IAM or runtime
control. Use only during separately approved C4-C recovery. Follow
MIGRATION_BACKUP.md for actual capture and restore verification.

Disable wake scheduling, stop admission and verify all cloud writers are
fenced, including existing AWS sessions and VPS delivery access. Independently
review current cloud state, database, journal, authorization receipts, external
side effects, exact VPS identity and reservation, ACK and pending ownership.
If write absence cannot be proven, use UNKNOWN, never NONE_PROVEN. Resolve
pending work through existing recovery before transferring ownership.

Create a private evidence summary with exactly these JSON fields:
cloud_fenced, original_restore_verified, latest_restore_verified, reconciled,
no_pending_or_owner, vps_and_external_effects_verified (all booleans), and
cloud_write_status (NONE_PROVEN, WRITTEN or UNKNOWN). Each true assertion
requires separately retained, current, owner-reviewed evidence. Restore flags
require actual backup/restore verification, not just manifest existence.
Retain the summary SHA-256 independently at review time; do not derive the
expected digest from an untrusted copy. Do not commit or upload private evidence.

From the project directory:

```bash
python cloud-runtime/rollback_review.py "$PRIVATE_EVIDENCE" --expected-sha256 "$REVIEWED_SHA"
```

Exit 0 means REVIEW only; exit 2 means blocked or reconciliation required.
Neither authorizes permission changes. The digest checks summary integrity,
not truth, freshness, or the continued absence of writers. Revalidate live
fencing and authoritative state immediately before any separately approved
permission transfer. After cloud writes or unknown status, never use the old
WSL snapshot: reconcile latest cloud state and verify its fresh restore first.
Keep both writers disabled if evidence is missing or conflicting.
