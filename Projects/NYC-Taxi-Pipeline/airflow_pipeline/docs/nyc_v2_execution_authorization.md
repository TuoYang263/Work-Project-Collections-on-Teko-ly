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

## Staging boundary

B2.2 is an offline-verifiable authorization contract plus the guarded Raw
Preparation entry point. The current scheduler remains discovery-only.
Legacy/manual runs without an automatic receipt retain their existing
behavior. A run bound to an automatic receipt cannot enter legacy raw
preparation without its policy gate, and `bound_pending` refuses automatic
compute until the next runtime integration wires the live policy gate through
trigger and task entry points. This deliberately prevents an accidental
manual/REST trigger of a half-integrated automatic execution.

B2.3 and subsequent resource work must integrate authorization into each
new side-effect boundary, enforce real task/subprocess/API timeouts (a receipt
deadline by itself cannot stop an in-flight call), lease renewable credentials,
verify the allowed Terraform plan and owned stack, and preserve safe cleanup
and certified recovery after policy expiry. No cloud API invocation is needed
for the B2.2 unit/regression tests.
