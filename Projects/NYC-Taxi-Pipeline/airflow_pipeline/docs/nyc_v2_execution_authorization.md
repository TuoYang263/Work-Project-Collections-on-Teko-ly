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

## B3 — guarded Redshift infrastructure and certified publication

This package implements the offline B3 adapter, not unattended release
acceptance. The existing discovery DAG remains unchanged until B4 wires an
all-outcomes cleanup path. `run_publication` defaults to
`cleanup_ready=False`; changing environment settings alone does not connect it
to the scheduler. Do not manually set that argument to bypass missing cleanup.

### Sequence and ownership

- A no-change/skip result returns before any AWS session or state mutation.
  For new work use the exact owned, automatically admitted, successful
  medallion child and its durable actual lineage; revalidate the original
  policy, receipt and deadline at subsequent side-effect boundaries.
- Extend the existing V2 run evidence (not the watermark, not a separate
  control store) with ordered `redshift_checkpoints`. A single STARTED
  claim precedes export/staging. Verify the Gold active manifest against
  the exact release, six Delta versions, table paths and logical window.
  Reuse a sealed local export if it matches; never overwrite incomplete
  export files or conflicting immutable S3 objects.
- Stage and verify the exact S3 release/manifest/COPY plan before starting
  Redshift. Retain the existing source-validation byte limits. The plan
  digest is computed from the independently pinned sealed release, then
  checked against the S3 readback by the original verifier.
- Use only the reviewed Frankfurt Terraform module at `6f24cae`, its
  provider lockfile, existing backend and state lock. Local copies and saved
  plans are isolated in a temporary directory, not committed. The source
  and deploy identities must match the existing account; the original
  `nyc-v2` and `nyc-v2-deploy` profile contracts are retained. The module
  content hashes protect the reviewed scope: an intentional Terraform change
  requires updating the plan validator and reviewed hashes together.
- Block on pre-existing fixed-name Redshift/COPY resources, tagged project
  network inventory or occupied CIDRs. The fresh plan must have exactly the
  15 approved creates. Reject imports, replacements, deletions, drift, extra
  resources, unapproved network/role/bucket/release or capacity changes.
  Persist PROVISION_INTENT before applying the exact saved plan. Verify the
  returned ARN identities, usage limit and persistent journal before SQL.
  Bind the actual workgroup UUID in a second saved plan that changes only
  COPY role trust; verify deployment again.
- Verify runtime database identity and the namespace's managed administrator
  identity; execute only the existing generated bootstrap grants and verify
  the COPY permission. Use the actual namespace's secret ARN in the Data API,
  never read or persist the secret value. A dedicated, narrow grant to the
  deployment role is needed for this operation; it has not been installed
  or verified by this patch.
- Reuse the existing DynamoDB SQL journal, load coordinator, reconciliation
  gate and publication coordinator. Every new Data API statement checks the
  same authorization deadline; the warehouse predecessor is **None** for
  this freshly created namespace, not the VPS active cache predecessor.
  Only PUBLISHED_VERIFIED and portable cache contract validation can write
  CERTIFIED with the exact manifest JSON, publication and reconciliation.
- CERTIFIED can be replayed read-only under the exact existing owner and
  matching durable Gold lineage, including after admission expiry; no S3
  re-upload, new warehouse or SQL. Any earlier incomplete checkpoint is an
  unresolved attempt: do not automatically rerun it, reset its state or
  adopt resources. B4 must reconcile its exact ownership, SQL and Terraform
  evidence before scoped cleanup or approved recovery. In particular a lost
  apply/SQL response is not proof of failure or absence.

### Activation and real acceptance

The trusted B4 caller must supply the cleanup interlock; only later set
`NYC_V2_REDSHIFT_RUNTIME_ENABLED=true` after operator approval. Set
`NYC_V2_REDSHIFT_MODULE_PATH` to a trusted read-only mount of the reviewed
`infra/redshift_serverless` module, including its provider lockfile. The
worker will need Terraform >=1.11 <2 and the existing scoped, renewable
credential profiles for backend, deployment and runtime. The current patch
does not install Terraform, mount profiles, change IAM, activate the DAG,
or run cloud actions. Explicit read-only preflight of the named profiles,
permissions, current stack inventory and budget is needed before live
acceptance. B5 must supply genuine renewable credentials, not captured
interactive tokens. The existing 4/4 RPU and daily 2 RPU-hour deactivate
limit are not a monetary cap.

B4 owns certified cache delivery, watermark commit, cleanup on all outcomes,
and interrupted resource reconciliation. B3 does not destroy any resources
or mutate VPS cache/Watermark. The certification checkpoint keeps the local
export until downstream delivery and recovery complete. A host shutdown can
interrupt Terraform, SQL or a process-group supervisor; no guarantee of
resource absence follows from the timeout. No live Terraform Plan, Apply,
bootstrap SQL, Spark export or AWS integration was run in the B3 scratch
test environment. The offline test suite uses real journal/state transitions,
reviewed plan-shape fixtures and fake AWS boundaries; run the live acceptance
only after B4/B5 close the remaining gates.

## B4 — certification, resource cleanup and delivery completion

The daily discovery DAG now has one exclusive-write publication task and an
`all_done` completion task. The medallion child is still observed by the
rescheduling sensor; no second scheduler or Airflow REST credentials are
introduced. A failed upstream task cannot be made green merely because
cleanup succeeds. The parent DAG timeout is 26 hours to leave room for
cleanup/delivery; **new paid work still uses the original admission
deadline (at most 24 hours)**. The DAG remains paused on creation.

The committed watermark still changes only via the existing verified
delivery/commit/ACK protocol. Normal ordering is:

1. Verify actual successful Gold execution and certify the portable release.
2. Reconcile and destroy the exact owned temporary Redshift stack.
3. Verify empty Terraform managed state and cloud resource absence.
4. Deliver the certified local export over the existing authenticated SSH
   transport, using the VPS predecessor (not the warehouse predecessor).
5. Commit the verified identity, acknowledge the VPS reservation, then
   release Execution Ownership only after durable cleanup evidence and ACK.

Cleanup before delivery deliberately bounds the lifetime of the expensive
warehouse. Redshift does not have to exist to replay a certified export.
Keep the local sealed export, S3 release artifacts, raw pins, persistent
DynamoDB journal, Terraform backend and run evidence; these are not temporary
stack resources. No S3/DynamoDB delete action is authorized by cleanup.

### Scope and recovery

- The exact 15 managed Terraform resource identities are recorded after
  successful initial apply, before trust binding or SQL. Only identity
  fields are stored, not raw Terraform state or credentials. A successful
  saved-plan apply followed by output/readback failure may retain a
  recoverable inventory. A failed or ambiguous initial apply, including a
  stale plan, is not permission to adopt newly observed resources.
- Cleanup uses the same fixed account, region, reviewed module and backend
  with locking. It accepts a saved destroy plan only when every remaining
  managed address and identity matches the recorded inventory and all
  managed actions are deletes. Unknown/drifting resources, replacements,
  imports, extra infrastructure and state changes stop the operation.
- Ordinary publication failure with known owned resources can be cleaned
  after the original process has stopped and the workgroup has no active
  SQL from either runtime or deploy role. A process-group termination
  ambiguity or hard host failure before certification/stopped evidence
  blocks destructive recovery; no blind destroy, reset or owner release.
  A partial state with unknown identities requires operator reconciliation
  using the existing Terraform runbook. Do not manufacture evidence, remove
  a state entry, force-unlock, or retry a paid phase to get past the guard.
- An expired or revoked new-work authorization is not an excuse to leave
  known owned resources indefinitely. Cleanup has a separate bounded
  20-minute **stop-only** attempt, guarded by the original receipt, exact
  current owner, recorded resource identities and existing AWS profiles.
  It cannot authorize new compute. Persist cleanup intent before apply;
  persist verified cleanup only after independent state and AWS readback
  of named, tagged and recorded network resources. An interruption leaves
  the owner and evidence in place. Next scheduled recovery can retry the
  remaining exact deletes or verify an already completed destroy.
- A complete certificate, lost publication response, lost commit/ACK
  response, or lost final task response is reconciled from the original
  execution and state. No new ETL, S3 export, warehouse or Redshift SQL
  starts just to recover delivery. A previously committed candidate never
  publishes again; the final release CAS checks ACK and cleanup proof.
  Failure before certification cannot be treated as a successful refresh.
- The worker must stay online or be recovered; local locks and Airflow
  trigger rules cannot guarantee cleanup after an abruptly stopped host.
  B5 must verify renewable credentials, existing restricted role
  permissions (including Redshift Data API ListStatements for active
  queries and scoped EC2 readback), the worker/module mount and actual
  Terraform provider state/plan shape before enabling the live runtime.
  No IAM policy or live credentials are changed by B4.

The new offline tests use durable local state plus mocked AWS/Terraform/SSH
boundaries. They do not prove cloud resource creation, actual deletion,
renewable login, or an end-to-end live refresh. Those remain B5 acceptance
work and require separate operator authorization.
