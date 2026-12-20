# NYC V2 B2.2 — execution authorization

Execution Ownership answers **who may own shared resources**. Authorization
answers **whether that owner may begin new automatic work**. Neither an owned
candidate, an AWS login, nor a successful STS call alone authorizes execution.

## Contract

- The scheduled discovery cadence is daily. Automatic admissions are separated
  by at least 86,400 seconds; the operator may approve a longer interval.
- The operator must explicitly approve the account, assumed role name, exact
  raw and serving buckets, and execution timeout (positive, at most 24 hours).
  No live policy is enabled or installed by this patch.
- Region is Frankfurt (eu-central-1). The policy digest includes the existing
  NYC V2 temporary Redshift stack scope (nyc-v2, nyc-v2-serving,
  nyc-v2-serving-wg, base/max 4 RPU, daily 2 RPU-hours deactivate).
  These limits describe the existing approved stack, not a monetary hard cap.
  Terraform plan/ownership enforcement and resource cleanup remain later steps;
  this module does not permit any provisioning or teardown.
- A trusted container reads a strict JSON policy from a path supplied by the
  operator. Mount it read-only to workers, keep credentials out of the file,
  and restrict changes to a trusted administrator. Example (illustrative only,
  NOT an approved runtime configuration):

  ```json
  {
    "schema_version": 1,
    "enabled": false,
    "account_id": "000000000000",
    "role_name": "UNCONFIGURED",
    "raw_bucket": "unconfigured-raw",
    "serving_bucket": "unconfigured-serving",
    "min_start_interval_seconds": 86400,
    "run_timeout_seconds": 3600
  }
  ```

  Do not enable until the actual role, bucket ownership, approved timeout and
  unattended renewable identity are independently verified and integrated.
  The example timeout is not a spending limit or an approved runtime duration.
- The trusted AWS adapter checks the STS assumed-role ARN and account from the
  same boto3 Session used for S3, plus region and bucket scope. This application
  guard supplements IAM; it does not mint credentials, verify IAM policy or
  prove ownership of AWS resources. Trusted worker code and read-only policy
  configuration are a prerequisite.

## Durable admission

`authorize_automatic_refresh` requires the existing matching pending candidate
and Execution Ownership before contacting STS. It uses the existing revision
CAS, flock, durable atomic replacement and the same state file to persist the
candidate, deterministic run ID, approved policy SHA-256, UTC epoch admission,
deadline and earliest next admission. No pending candidate means no AWS call;
no-change discovery must return before even requesting admission.

Receipt replay under the unchanged policy retains the original timestamps.
Expiry, policy change, wrong identity, different binding, competing revisions,
or a clock moving before admission all deny new automatic work. An already
bound legacy/manual run is never silently adopted. The last receipt survives
commit and owner release, so a process restart or successor cannot reset the
frequency limit. State schemas 1–3 remain readable and unchanged when no
receipt exists; schema 4 is used after the first actual automatic admission.
Older binaries must not be used to write schema 4 state.

`prepare_automatic_raw_revisions` requires an existing receipt; it loads the
policy again before the download / ingestion / binding boundaries, under the
existing raw preparation lock. It constructs its S3 client from the same
verified AWS Session. If a previously permitted upload completes after the
deadline, record its immutable pin before stopping further work. Never discard
completed evidence merely because the authorization expired.

An expired/revoked receipt does not release ownership, grant a new run,
extend the deadline, or delete resources. Existing certified delivery and
ACK/reconciliation paths remain independent of admission. A new automatic
attempt after expiry needs deliberate recovery; it is not implemented here.

## B2.3 — controlled ETL runtime

The existing daily discovery DAG now prepares a newly reserved candidate,
admits it under the live policy, pins raw revisions, checks them remotely,
and submits the existing medallion DAG with the deterministic bound run ID.
No-change, busy owner, and recovery-required results skip admission. An
unadmitted pre-existing pending candidate needs explicit recovery, not
implicit auto-adoption. An existing exact child run is observed, not reset
or submitted a second time. An unexpected run, mismatched evidence or failed
child stops the controller without releasing its ownership.

The operator must configure these environment variables on the trusted
Airflow worker (and mount the policy read-only):

- `NYC_V2_REFRESH_POLICY_PATH`: approved policy JSON path
- `NYC_V2_RAW_BUCKET`, `NYC_V2_SERVING_BUCKET`: exact approved buckets
- AWS SDK region and renewable credential provider (the existing
  `AWS_REGION` (defaults to eu-central-1) and optional `AWS_PROFILE`).

Without an enabled policy, new automatic admission is not performed.
This patch does not mount a policy, configure IAM, enable a schedule, or
create AWS resources. Legacy/manual execution remains supported, and
legacy entry points without the live policy gate cannot start auto compute.

A rescheduling Airflow sensor observes the child without holding a worker
slot or the exclusive write pool while it waits. Success requires durable
V2 run evidence and matching published lineage, not merely a successful
Airflow state. The sensor does not deliver caches, commit Watermark, release
ownership or create/destroy infrastructure. Those remain separate operations.

Each automatic stage rechecks live policy, exact run ownership, active run
evidence and deadline inside the worker and subprocess. The parent bounds
the subprocess by the original admission deadline and terminates its process
group on timeout or cancellation. Automatic retries of compute tasks are
rejected: Airflow retry/clear is not proof that the previous writer has
stopped. Do not clear tasks or discard ownership to bypass recovery.
After a hard worker/host failure, reconcile process quiescence, durable
evidence and owned resources before further writes. These checks do not prove
termination of every remote API call or orphan after abrupt host death.

B2.4+ still needs controlled resource lifecycle, certified delivery/commit,
failure reconciliation, and actual renewable credentials and runtime
acceptance. The receipt is not a monetary hard cap. No live cloud
invocation is required by the B2.3 unit/regression suite.

## B2.4 — terminal evidence recovery and local process supervision

For an already admitted, exactly bound child, the scheduler may reconcile a
lost success or failure callback after authorization expiry/revocation. It
does not authorize new compute. Under the existing run evidence write lock,
the adapter rereads Airflow metadata, verifies exact DAG/run/conf, checks
the execution contract, and only repairs a matching RUNNING V2 record.
Success additionally requires the original durable Gold lineage and, for
supervised stages, all four successful exit receipts. Failure needs actual
failed task IDs; missing evidence or conflicting terminal states are never
fabricated or overwritten. A delayed matching callback is idempotent.
Ownership and the committed watermark are unchanged by this operation.

Before each automatic local Spark stage, the parent persists a launch intent
in the existing V2 run evidence. Duplicate deliveries (even try number 1)
and unresolved predecessors cannot start a second subprocess. The supervised
parent reaps the child, then checks the local process group is absent before
recording an exit. A process group still present after the bounded observation,
permission errors, or supervisor death leave an unresolved STARTED receipt.
A failed run is always reported as failed and retains ownership.

**Operational boundary:** OBSERVED_EXIT describes only observed supervised
process groups in the current Linux worker namespace; it is not proof of
host-wide quiescence, termination of escaped/remote processes, or AWS
resource cleanup. UNKNOWN is not permission to retry. Do not clear tasks,
edit metadata or delete evidence to restart a run. Under the current
one-run-per-candidate policy, automatic failure cannot be rebound as an
ordinary manual run or receive a fresh automatic grant. The existing
explicit retry reservation for legacy/manual refreshes still requires an
independent trusted quiescence verifier. Recovery that would start another
automatic paid attempt requires a separately approved policy and actual
worker/resource reconciliation; no new retry allowance is installed here.

Apply this code while no automatic ETL is active; existing B2.3 terminal
lineage remains readable without stage receipts. No policy, volume, IAM,
Terraform, or serving deployment change is required for offline tests.
