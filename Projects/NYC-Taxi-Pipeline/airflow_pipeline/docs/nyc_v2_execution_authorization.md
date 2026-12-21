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

## B5 — reproducible worker and external workload identity preparation

**Scope:** runtime preparation only, not a declaration of live acceptance.
The new runtime Compose overlay replaces `docker-compose.nyc-v2-dev.yaml`
and any temporary AWS/session or Delta overrides. The existing base and
override files, Celery worker, scheduler, initialized external
`nyc-v2-control` and `nyc-v2-delta` volumes are reused. The development
overlay remains available for deliberately manual operations. Do not layer
the two modes together. Do not run `compose down -v` or initialize missing
state. Inspect actual mounts before changing the worker.

The existing Airflow 2.8.1/Python 3.11 image adds OpenSSH and Terraform
1.14.6 from the official checksummed release. The provider version and
Terraform module are unchanged. Updating the worker image or application
does not run a DAG, provision Redshift or refresh data. Real Docker build
and import are separate validation on the execution host.

### Identity contract (outside AWS)

A dedicated operator-owned Linux directory outside the repository is
mounted read-only on the worker at `/run/nyc-v2`. No keys, certificate
private keys, STS session tokens, SSH agent socket or credential-bearing
profile files are copied into an image or committed. Do not mount the
developer's whole `~/.aws` or export their static/temporary keys into the
runtime. The directory must be on a Linux filesystem supporting permissions.
Use the actual worker UID/GID, not an assumed host UID; configuration and
private key files must be readable by the worker but not by group/other.

Expected layout:

```text
runtime/
  refresh_policy.json     # explicit policy; initially enabled=false
  aws/
    config                # role and approved credential-process config (0600)
    empty_credentials     # empty regular file (0600)
    bin/                  # trusted executable credential helper, if applicable
    identity/             # workload certificate/key, if applicable
  ssh/
    known_hosts           # independently verified server key, no trust-on-first-use
    id_ed25519            # dedicated restricted delivery key (0600)
```

Profile names are part of the existing B3 Terraform contract. Use an approved
renewable external credential provider as `nyc-v2`; this profile must
represent a **separate scoped source role**, not the developer/Admin or one
of the deployment/runtime roles. The source role has only the required
backend operations and permission to assume the exact existing two roles.
It does not itself need Redshift provisioning or ETL permissions. Provider
assume_role in Terraform already selects `NYCV2TerraformDeployRole`.

Illustrative AWS config (substitute the actual approved helper and arguments;
these are not a real credential configuration):

```ini
[profile nyc-v2]
region = eu-central-1
credential_process = /run/nyc-v2/aws/bin/APPROVED_HELPER APPROVED_ARGUMENTS

[profile nyc-v2-runtime]
region = eu-central-1
source_profile = nyc-v2
role_arn = arn:aws:iam::438336772967:role/NYCV2RuntimeRole
role_session_name = nyc-v2-runtime
duration_seconds = 3600

[profile nyc-v2-deploy]
region = eu-central-1
source_profile = nyc-v2
role_arn = arn:aws:iam::438336772967:role/NYCV2TerraformDeployRole
role_session_name = nyc-v2-deploy
duration_seconds = 3600
```

The provider must actually return renewable temporary sessions with an
expiration, without an interactive login at each refresh. An ordinary
human SSO session or a cached STS token does not meet that requirement.
For WSL/Hetzner outside AWS, evaluate existing approved workload identity
first. IAM Roles Anywhere with an external, operator-controlled CA is a
candidate if no existing provider suffices; AWS Private CA is not required.
Any CA/trust-anchor/profile/role creation or IAM trust modification needs
a separate reviewed decision. Do not keep a root CA private key in the
worker or create standing administrator credentials. Certificate renewal,
revocation and host identity protection must be included in the decision.
The source role name is explicitly supplied as `NYC_V2_SOURCE_ROLE`;
the code checks the actual assumed-role identity prior to provisioning
and cleanup. The runtime and deploy role names are fixed by existing
R3/R4/B3 contracts. Do not invent policy grants before inspecting the
actual IAM policies.

In the scope review confirm the source role's backend access to the already
existing state object and lock file, with lock-file-only deletion; no raw,
serving release, state object or DynamoDB table deletion. Verify the existing
role grants for raw revision GET/HEAD/list/write as required, staging and
DynamoDB journal, bootstrap/SQL, temporary resource inventory and exact
Terraform cleanup, and deny unrelated writes. Review role trust, permission
boundaries and account/region constraints. Use IAM administrative read-only
inspection separately from the workload identity, then make any needed
narrow change only after approval. Role name and STS alone cannot prove
effective permissions.

### SSH delivery

Use a dedicated noninteractive key restricted on the cache host to the
existing forced `scripts.refresh_ssh_transport receive` command with
the operator-approved absolute project directory, interpreter, cache
root and byte limit. Use an isolated unprivileged delivery account where
practical; at minimum restrict this key to the fixed command and disable
shell/PTY/forwarding/agent access. Do not install a general administrator
key. Verify the server host key fingerprint through the existing trusted
host-administration channel before populating known_hosts. The automatic
overlay sets `NYC_V2_DELIVERY_USE_AGENT=false`, so agent access is explicitly
disabled. The old manual operator transport is unchanged unless explicitly
configured otherwise. SSH host key verification and the certified receiver's
reservation/ACK contract remain in force. Install/update the receiver only
under explicit VPS authorization.

### Operator configuration and worker switch

Use a local Compose environment file outside the repository, containing
**only** these operator-provided names/paths (not secrets):

```dotenv
NYC_V2_RUNTIME_DIR=/absolute/linux/path/outside/repository
NYC_V2_SOURCE_ROLE=REVIEWED_SOURCE_ROLE
NYC_V2_RAW_BUCKET=approved-raw-bucket
NYC_V2_SERVING_BUCKET=approved-serving-bucket
NYC_V2_REDSHIFT_RUNTIME_ENABLED=false
NYC_V2_DELIVERY_HOST=approved-cache-host
NYC_V2_DELIVERY_USER=approved-delivery-user
NYC_V2_DELIVERY_PORT=22
NYC_V2_DELIVERY_REMOTE_PROJECT=/approved/remote/airflow_pipeline
NYC_V2_DELIVERY_REMOTE_PYTHON=/approved/remote/venv/bin/python
NYC_V2_DELIVERY_CACHE_ROOT=/approved/cache
NYC_V2_DELIVERY_MAX_BYTES=33554432
NYC_V2_DELIVERY_TIMEOUT=900
```

Use the **actual** approved buckets and paths; the byte limit defaults to
B3's existing 32 MiB serving-release limit. Preserve the existing
`refresh_policy.json` schema and set enabled=false initially, with operator
approved account, runtime role, exact bucket scope, minimum start interval
and bounded run timeout. Do not infer the approved timeout or dollar limit
from an example. The example environment file is not authorization.

First build the image without enabling any runtime configuration. From the
project root (same Compose project name as the existing Airflow stack):

```bash
docker compose -p nyc-taxi-pipeline \
  -f docker-compose.yaml -f docker-compose.override.yaml \
  build airflow-worker
```

This is a build only, not a restart or DAG trigger. It downloads dependencies
but makes no AWS requests. Before the worker switch, check that the refresh
DAG is paused and no running/queued tasks or unresolved owned resource
operation will be interrupted; confirm existing named volumes. Do not
stop other services or use another project name. After operator-approved
runtime files and the existing project's .env are in place, use
`--env-file .env --env-file "$RUNTIME_ENV"` (omit the first flag only
if the project has no .env) together with these Compose files:

```text
-f docker-compose.yaml -f docker-compose.override.yaml
-f docker-compose.nyc-v2-runtime.yaml
```

Set `NYC_V2_EMPTY_GCP_DIR` in the external runtime environment to an existing,
empty Linux directory. The runtime overlay replaces the worker GCP credential
mount with this read-only directory and clears GOOGLE_APPLICATION_CREDENTIALS.
Do not apply this overlay to a worker expected to execute legacy BigQuery jobs.

First validate Compose using `config --quiet`; do not print merged
configuration containing unrelated secrets. Only after verifying mounts and
idle state, recreate just `airflow-worker` with
`up -d --no-deps --force-recreate airflow-worker`. Do not reuse the manual
credential-injecting overlay or the temporary AWS/delta overlay files.
Leave automatic admission disabled.

### Acceptance order — no cloud writes until approval

1. Inside the prepared worker run
   `python -m scripts.refresh_runtime_preflight` (local only; no AWS or SSH).
   It checks the fixed module hashes, Terraform version, SSH command and
   private file modes, the exact profile chain, absence of ambient
   credentials, policy scope and existing durable state.
2. With explicit operator permission, run
   `python -m scripts.refresh_runtime_preflight --aws`. This requests only
   STS identity for the three scoped profiles; it checks actual assumed role
   and SDK refreshable provider type, not IAM authorization or real renewal.
   Independently verify real renewal with the selected provider (including
   certificate or other upstream credential expiry) without user login.
3. Inspect IAM, Terraform backend lock scope, existing inventory, budget
   notifications and real SSH readback under separate authorization.
   Do not treat the application guard as AWS IAM policy or a monetary cap.
   Do not use a destructive test just to prove a denial.
4. Only after the agreed live acceptance budget, timeout, role permissions,
   provider renewal, restricted delivery and recovery state are confirmed,
   enable the policy and Redshift runtime. Keep the DAG paused until the
   authorized first controlled trigger. On a changed source, the DAG checks
   local configuration and all three temporary STS identities BEFORE
   reserving the candidate. A no-change path never calls this new guard or
   requests new AWS work. Runtime admission repeats the local guard before
   any raw ingestion. Existing recovery remains independent of new-work
   authorization.
5. Observe the actual child ETL, certified publication, owned temporary
   resource cleanup, exact VPS readback, Watermark/ACK/owner release and
   subsequent no-change result. Reconcile failure/interruptions from the
   actual evidence rather than resetting or rerunning the candidate. A
   powered-off WSL host cannot provide continuous scheduling or emergency
   cleanup; hosting the runtime on an always-online worker and verifying
   credential rotation/host recovery must be addressed before claiming 24/7.

The patch implements B5 prerequisites and guards. The actual provider,
permissions, external files, worker image build, remote setup, live renewal
and AWS/VPS acceptance are not verified by offline tests.
