# C4 migration backup and isolated restore contract

Status: offline implementation; this is **not** a production cutover approval.
Baseline: `dd378116c4553b6e24d72eea24e8b5e93afb82a1`.
No change to the existing Watermark, policy, scheduled interval, role chain,
publication or activation paths.

## Boundaries

- C4-C must obtain separate owner approval for stopping admission, consistent
  capture, actual cloud apply and writer fence. A previous zero-run snapshot
  is not quiescence. Stop/verify *all* Airflow writers (scheduler,
  dag-processor, worker and any alternate job/CLI), inspect Celery queues,
  unfinished DAG/task metadata, external effects, pending owner, ACK and VPS
  reservation. The source PostgreSQL server stays available for logical dump;
  no application may write it during capture.
- Use the exact running worker view (nested named volumes for
  `/opt/airflow/data/control` and `/opt/airflow/data/delta`, not only the
  outer WSL bind). Retain raw/staging/certified evidence and Delta history.
  Preserve worker logs and scheduler/processor logs in distinct trees.
  Confirm the actual mount IDs and numeric ownership before copying.
- Only a new operator-owned, mode-0700 directory on verified encrypted
  native Linux storage is suitable for the backup and separate restore.
  NTFS-permission emulation, unencrypted temporary files and unencrypted
  swap are not suitable. Check available bytes and backup/retention cost
  first. No upload to ChatGPT, GitHub, public cache, or ordinary CI artifacts.
- Exclude credentials, environment files, private worker config, Terraform
  credentials and the obsolete GCP mount. Preserve separately under approved
  private provisioning: Fernet key (required for existing encrypted DB
  fields), runtime policy and its exact SHA-256, restricted SSH configuration,
  and approved database credentials. Do not copy the developer credential
  chain to EC2. Validate decryptability/key identity privately during C4-C.
  The manifest only records the policy digest, not its contents.
- Never copy a live PostgreSQL filesystem. Do not copy the Redis filesystem.
  The absence of broker work must be checked before backup. No automatic
  removal of retired volumes or historical source files.
- No general exclusion mechanism. A reviewed old `data/control.pre-volume-*`
  directory may be omitted only by specifying its exact relative name using
  the same repeatable `--exclude-retired-control` flag on source inventory
  and sealing. Any symlink, hard link, special file, unknown mount or suspicious
  credential entry blocks the tool; inspect and resolve without modifying
  authoritative source evidence. Do not silently drop active log content.

## C4-C operator sequence (do not execute during offline patch acceptance)

Commands below specify contracts with variables for freshly verified
identities; they are not ready-to-run production commands. Do not substitute
historical log identities for a fresh observation.

1. Establish quiescence and prevent admission/writes. Obtain exact source
   Git revision, worker image ID, committed revision and state SHA-256,
   independently verified VPS active pointer without reservation,
   policy SHA-256, exact Postgres 13 digest and source database identity.
   The VPS pointer file is a private exact `DeliveryIdentity.as_active_pointer()`
   JSON object, not a manually constructed success flag. Record live evidence
   of cleanup and the authority boundary.
2. On the reviewed Docker host, use a read-only helper view of only required
   active mounts, not the credential-bearing worker mount set. Construct
   `SOURCE_VIEW` with the following layout:

   ```text
   data/                         # active worker view, including nested mounts
   logs/                         # worker log mount
   historical_logs/
     scheduler/                  # separate scheduler log mount
     dag-processor/              # separate processor log mount
   ```

   Use the same synthetic `historical_logs` wrapper mode/owner in backup.
   Check source inventory, then byte-copy to a new private backup root with
   numeric UID/GID/mode preservation (e.g. a reviewed tar transfer preserving
   nested mounts and excluding only exact approved retired paths), and
   repeat source inventory. The two independent digests must match.
   Do not derive the source digest from the copy. Source view contains
   no `db` directory. Run from `airflow_pipeline` with verified dependencies:

   ```bash
   python -m scripts.c4_migration_backup source-tree "$SOURCE_VIEW"
   ```

   Store the resulting digest separately as `SOURCE_TREE_SHA`. If needed
   append an exact reviewed `--exclude-retired-control data/control.pre-volume-NAME`
   to both source observations and later seal. Actual helper mount commands
   depend on current Docker inspection and are issued only at migration.
3. While all DB writers remain stopped, capture logical database archive,
   complete schema (including ownership/ACL) and read-only fingerprints.
   Redirections must be into already-created private encrypted storage.
   Use actual verified PostgreSQL container ID, run PostgreSQL's native
   version-matched tools, and abort on any failed command. Example:

   ```bash
   set -euo pipefail
   umask 077
   mkdir -m 700 -- "$BACKUP/db"
   docker exec "$PG_CONTAINER_ID" pg_dump -Fc --no-password -U airflow -d airflow \
     > "$BACKUP/db/airflow.dump"
   docker exec "$PG_CONTAINER_ID" pg_dump --schema-only --no-password -U airflow -d airflow \
     > "$BACKUP/db/schema.sql"
   docker exec -i "$PG_CONTAINER_ID" psql -X -qAt -v ON_ERROR_STOP=1 -U airflow -d airflow \
     < "$PROJECT/cloud-runtime/migration_db_fingerprint.sql" \
     > "$BACKUP/db/fingerprint.jsonl"
   ```

   Fingerprint includes database encoding/collation/ctype and major version,
   all ordinary user tables (counts plus order-independent SHA-256 of row
   SHA-256s), and sequences (value/called flag). Unsupported relation types
   or large objects block. Keep read-only SQL and timeout; don't lower the
   verification standard to work around an unexpectedly large DB. Roles
   and other cluster-global objects are not included in a per-database dump;
   confirm the necessary role/ownership configuration separately. Preserve
   source/target DB client version to avoid irrelevant schema differences.
4. Seal only when the source tree/state identities and no-owner/no-pending
   boundary match; the entire backup includes `data`, `logs`,
   `historical_logs`, and `db` (three exact files above).

   ```bash
   cd "$PROJECT/airflow_pipeline"
   python -m scripts.c4_migration_backup seal "$BACKUP" \
     --revision "$REVISION" --state-sha256 "$STATE_SHA" \
     --vps-pointer-file "$VPS_POINTER_FILE" --source-commit "$SOURCE_COMMIT" \
     --worker-image "$WORKER_IMAGE_ID" --policy-sha256 "$POLICY_SHA" \
     --source-tree-sha256 "$SOURCE_TREE_SHA"
   ```

   Retain `C4_MANIFEST_SHA256` independently in private owner evidence;
   don't recalculate it from a possibly tampered backup as a trust anchor.
   Seal creates the manifest exclusively (0600); never replace one. It
   checks content, byte size and numeric owner/group/mode per entry,
   reuses the control inventory digest, validates existing state schema,
   and compares independently observed exact source/restore identities.
   Flush/sync staged files according to the encrypted storage procedure
   before disconnecting storage. The digest is an integrity check, not
   encryption/signature or proof that quiescence actually happened.
5. Restore test: verify backup and copy files into a separate fresh private
   encrypted scratch directory. The supplied helper launches a disposable
   PostgreSQL 13 container from a locally present reviewed immutable image,
   with no network, ports, bind mounts, credentials or application services;
   PG data uses a bounded 512 MiB tmpfs (encrypted/disabled host swap).
   It uses `pg_restore --exit-on-error --single-transaction`, re-dumps
   schema and captures restored DB fingerprints, checks every staged file
   and its permissions, then removes only its own container. Do not pass
   a production path. If native ownership cannot be preserved or the
   temporary DB exceeds capacity, stop and review a safe alternative.
   The local Docker host must already have the exact PostgreSQL image
   (no automatic pull). The Python interpreter needs the existing project
   dependencies. No secret output is needed:

   ```bash
   bash "$PROJECT/cloud-runtime/restore_migration_smoke.sh" \
     "$BACKUP" "$NEW_PRIVATE_SCRATCH/restore" "$MANIFEST_SHA" \
     "$POSTGRES13_IMAGE_DIGEST" --confirm-isolated-encrypted-scratch
   ```

   A failure preserves private scratch for inspection and blocks launch.
   A success is only a staged restore evidence match. It does not prove
   target EBS restore or that the source remains fenced.
6. C4-C separately restore to actual encrypted EBS while all cloud admission
   remains disabled, verify the same durable state, data, DB, policy, runtime
   release identity, filesystem/volume identity and native Airflow UID/GID
   and lock/write permissions. Never set unsafe world-writable production
   modes just to match a WSL source. If a reviewed permission normalization
   is needed, retain original manifest and verify the explicit mapping
   separately. Retain historical scheduler/processor logs privately without
   merging conflicting log paths. Check the real Airflow DB migrations and
   DAG parsing from the approved immutable image (no worker/ scheduler
   admission until fenced). Revalidate current VPS identity, policy, IAM/
   SSH, owned external cleanup and source fence before enabling cloud writes.

After any cloud write, cloud state is authoritative. Never restore the old WSL
snapshot as rollback; first reconcile the latest cloud state, active VPS,
Watermark/ACK/owner and external effects, verify new backup/restore and fence
cloud before transferring writer ownership back.

## Limits

Local offline tests use real state-schema parsing and synthetic file/DB
fingerprint evidence. No PostgreSQL server or Docker was available in the
patch build environment; SQL, archive restore and real source/target mount
behavior require the authorized isolated run. Actual encryption, source
quiescence, role/secret provisioning, EBS restore, single-writer fencing and
AWS cost are independent gates. This helper is not part of unattended
refresh and has no ability to trigger data processing.
