
# NYC V2 — Redshift Cloud Integration Acceptance Report

| Metadata | Value |
| --- | --- |
| Development Milestone | R4.4 |
| Integration Date | 2026-12-03 to 2026-12-04 |
| Branch | feature/nyc-v2 |
| AWS Region | eu-central-1 |
| Integration Status | PASS — Controlled Live Experiment |
| Infrastructure Status | Temporary Resources Destroyed |
| Reproducibility Status | Pending Live Regression |
| Publication Status | Not Performed |

## 1. Purpose and Scope

This document records the real AWS integration and acceptance
results of the NYC V2 Redshift serving infrastructure.

The experiment validates:

- Certified Gold release ingestion.
- Persistent execution journaling.
- Optimistic concurrency control.
- Transaction failure handling.
- Statement-level execution recovery.
- Data reconciliation.
- Idempotent replay.
- Infrastructure lifecycle management.

The experiment does not validate serving publication,
dashboard integration or automated infrastructure provisioning.

This document does not authorize AWS resource creation,
SQL execution, COPY operations or resource destruction.

## 2. Architecture and Execution Boundaries

The integration uses:

- Amazon S3 for immutable serving release storage.
- Amazon Redshift Serverless for temporary analytical compute.
- Amazon DynamoDB for persistent execution journaling.
- Terraform for infrastructure lifecycle management.
- Redshift Data API for controlled SQL execution.
- IAM roles and permission boundaries for access control.

Persistent data and execution evidence are separated from
temporary analytical infrastructure.

Redshift infrastructure is provisioned only when required
and destroyed after the approved execution session.

Infrastructure deployment, SQL execution and destructive
operations require explicit authorization.

## 3. Certified Source Release

| Attribute | Value |
| --- | --- |
| Release ID | airflow-a521894129ca813bd8977d28 |
| Window Start | 2023-01-01 |
| Window End (Exclusive) | 2023-04-01 |
| Temporal Anchor | PICKUP_DATETIME |
| Verified Source Objects | 14 |
| Verified Source Bytes | 14,047,189 |
| Source Integrity | PASS |

### Integrity Fingerprints

Release manifest SHA-256:

`da41f39ecb98dca133d30d5e7761b81f8a440e2bfe21db0fb294408941d75684`

Approved COPY plan SHA-256:

`d6e8ce6961feac011f887d87555bf0f8334fd9a15389f8d69f7453ba692bcb63`

The approved source release remains immutable.

Neither incident recovery nor infrastructure teardown
requires modifying the certified source objects.

## 4. Live Integration Acceptance

| Acceptance Item | Result |
| --- | --- |
| Source integrity verification | PASS |
| Private Redshift deployment | PASS |
| Deployment safety guard | PASS |
| Persistent DynamoDB journal | PASS |
| Conditional operation reservation | PASS |
| Optimistic concurrency protection | PASS |
| Statement ID persistence | PASS |
| Transaction rollback observation | PASS |
| Poll interruption recovery | PASS |
| Controlled retry experiment | PASS |
| Six-table reconciliation | PASS |
| Idempotent replay | PASS |
| Infrastructure teardown | PASS |
| Serving publication | NOT PERFORMED |

These results describe the controlled live experiment.

They do not imply that subsequent implementation changes
have already passed live regression testing.

## 5. Data Reconciliation

All six loaded Gold tables were reconciled against their
expected row counts.

| Gold Table | Expected Rows | Observed Rows | Result |
| --- | ---: | ---: | --- |
| trip_summary_hourly | 2,159 | 2,159 | PASS |
| zone_summary_pickup_daily | 18,899 | 18,899 | PASS |
| zone_summary_dropoff_daily | 22,455 | 22,455 | PASS |
| flow_imbalance_daily | 22,523 | 22,523 | PASS |
| airport_economics_daily | 450 | 450 | PASS |
| od_corridor_daily | 577,228 | 577,228 | PASS |
| **Total** | **643,714** | **643,714** | **PASS** |

The reconciliation gate confirmed that all expected row
counts matched the observed Redshift results.

Source integrity and row-count reconciliation constitute
the acceptance criteria for this experiment.

Row-count equality alone does not establish complete
row-level equivalence or semantic correctness.

Successful reconciliation does not authorize publication.

## 6. Failure Investigation and Resolution

### 6.1 Initial Failure

The initial manifest-based COPY operation failed with:

    COPY with MANIFEST parameter requires full path
    of an S3 object.

Redshift error code: 8001.

The error initially suggested an invalid manifest path.

However, investigation confirmed:

- The approved manifest path was correct.
- The source objects passed integrity verification.
- The failed transaction was rolled back.
- No staging tables remained after the failed load.

A subsequent direct Parquet COPY exposed an IAM role
credential authorization failure.

### 6.2 Authorization Findings

The investigation identified two authorization requirements:

1. The runtime database user must have permission to use
   the dedicated COPY role.
2. Redshift must be able to assume that role under the
   applicable database-user trust condition.

The database authorization was corrected using an explicit
ASSUMEROLE grant for the dedicated COPY role.

The IAM trust policy was corrected by adding an exact
database-user ExternalId condition associated with the
approved Redshift workgroup.

Following these changes:

- Direct Parquet COPY succeeded.
- Manifest-based COPY succeeded.
- The controlled release load succeeded.
- All six reconciliation checks passed.

The original source release and COPY plan remained unchanged.

### 6.3 Investigation Limitations

The exact internal AWS request context was not captured.

The successful authorization changes establish strong
evidence for the observed incident resolution, but do not
establish that every Redshift error 8001 has the same cause.

Future incidents must be diagnosed using their own
execution evidence.

## 7. Execution Recovery and Idempotency

### 7.1 Persistent Execution Journal

The persistent DynamoDB journal records execution identity
and state independently of the Redshift infrastructure.

The journal preserves:

- Operation identity.
- SQL fingerprint.
- Namespace identity.
- Statement ID.
- Execution state.
- Revision number.
- Execution details.
- Last update timestamp.

Conditional writes protect operation reservation and
prevent stale state updates.

The original execution records remain available after
the temporary Redshift environment is destroyed.

### 7.2 Unknown Execution Outcome

An unknown execution outcome must not be interpreted
as a failed transaction.

When a submission or polling interruption occurs:

1. Preserve the existing journal record.
2. Inspect the original statement when its ID is available.
3. Verify the observed execution status.
4. Update the journal using the expected revision.
5. Resume only when the observed state permits recovery.

If the original statement cannot be identified or its
outcome cannot be established, stop execution.

Do not blindly resubmit SQL.

### 7.3 Confirmed Terminal Failure

A confirmed FAILED or ABORTED operation requires
manual investigation.

Before a new execution is authorized:

1. Confirm the original terminal execution state.
2. Inspect transaction rollback evidence.
3. Inspect the target schema and table state.
4. Identify and resolve the failure cause.
5. Preserve the original journal history.
6. Revalidate the approved source and execution plan.
7. Obtain explicit execution authorization.

Generating a new operation identity must never be used
merely to bypass existing journal protection.

For a fresh deployment, verify the new workgroup and
namespace identities before executing the release.

### 7.4 Controlled Retry Experiment

The live integration used a separately authorized
controlled execution attempt after confirming the
original transaction failure and empty staging inventory.

The controlled attempt validated:

- Recovery of the original submitted statement.
- Prevention of duplicate operation reservation.
- Rejection of stale journal revisions.
- Completion of the remaining load operations.
- Successful reconciliation.

This same-target retry was an experimental,
manually controlled procedure.

It is not a general-purpose automatic retry mechanism.

### 7.5 Idempotent Replay

The completed release was replayed after successful loading.

Observed results:

- Completed operations skipped: 7.
- Additional SQL submissions: 0.
- Repeated data loading: not performed.
- Publication authorization: false.

The replay demonstrated that completed operations
were recognized and skipped using persistent execution
evidence.

## 8. Reproducibility Improvements

### 8.1 Deployment Guard Compatibility

Git commit: `3f2d1db`

Changes:

- Support the observed IAM role association response format.
- Recognize in-sync IAM role associations.
- Avoid mutually exclusive usage limit filters.

Verification:

- 156 targeted regression tests passed.
- Live deployment guard passed.
- Private network checks passed.

### 8.2 Scoped COPY Role Trust Binding

Git commit: `e390c20`

Changes:

- Preserve the original IAM trust statement.
- Introduce an explicitly approved workgroup UUID.
- Generate an exact database-user ExternalId condition.
- Avoid hardcoding identifiers from previous deployments.
- Avoid circular Terraform resource dependencies.

Verification:

- Terraform formatting passed.
- Terraform validation passed.
- Git diff checks passed.

The revised two-phase deployment procedure has not yet
been validated against live AWS.

The deployment role's permission to update the dedicated
COPY role trust policy must also be verified.

### 8.3 Database Bootstrap Authorization Plan

Git commit: `8b82ba8`

Changes:

- Generate deterministic database authorization SQL.
- Validate the workgroup and COPY role account identity.
- Restrict the expected database and runtime role.
- Generate explicit ASSUMEROLE privilege verification.
- Separate plan generation from SQL execution.

Verification:

- Bootstrap unit tests: 14 passed.
- Redshift-related regression tests: 179 passed.
- Black formatting: PASS.

The 179-test result includes the bootstrap tests.

The generated plan has not yet been executed against
a newly provisioned Redshift environment.

## 9. Repeatable Deployment Procedure

The following procedure defines the intended execution
sequence for the next authorized deployment.

### Phase A — Infrastructure Provisioning

1. Verify the approved source release and plan.
2. Confirm deployment identity and budget constraints.
3. Review the initial Terraform plan.
4. Obtain explicit infrastructure authorization.
5. Create the dedicated temporary infrastructure.

### Phase B — Scoped Trust Binding

1. Obtain the actual deployed workgroup identity.
2. Verify its account, region and UUID.
3. Review the second Terraform plan with the approved
   workgroup UUID.
4. Verify the required IAM trust update permission.
5. Confirm that no unintended resource replacement
   or unrelated modification is introduced.
6. Apply the explicitly approved trust-binding change.

### Phase C — Database Bootstrap

1. Establish the approved runtime database identity.
2. Verify the dedicated database and deployment target.
3. Generate the database bootstrap authorization plan.
4. Review the generated SQL statements.
5. Obtain explicit SQL execution authorization.
6. Execute the bootstrap SQL as the approved administrator.
7. Verify the ASSUMEROLE privilege as the runtime user.

Revoking PUBLIC privileges must only be performed in the
dedicated and explicitly approved NYC V2 environment.

### Phase D — Release Loading

1. Run the existing deployment and source guards.
2. Verify the approved COPY plan.
3. Obtain explicit release loading authorization.
4. Execute the release load through the existing coordinator.
5. Preserve statement IDs and journal evidence.
6. Run data reconciliation.

No publication is permitted until its independent
acceptance requirements are satisfied.

### Phase E — Teardown

1. Preserve required execution and acceptance evidence.
2. Review the Terraform destruction plan.
3. Obtain explicit destructive-operation authorization.
4. Destroy temporary Redshift infrastructure.
5. Verify the post-teardown resource inventory.
6. Detach temporary execution permissions.
7. Retain the approved persistent resources.

Use current deployment identifiers and secret references.

Never reuse identifiers from previously destroyed
infrastructure without verification.

## 10. Infrastructure Lifecycle Acceptance

The controlled live experiment successfully destroyed
all 15 temporary Terraform-managed resources.

### Temporary Resources

| Resource or Check | Final Observed State |
| --- | --- |
| Redshift workgroups | 0 |
| Redshift namespaces | 0 |
| Redshift snapshots | 0 |
| Redshift recovery points | 0 |
| Redshift usage limits | 0 |
| Associated network interfaces | 0 |
| Associated VPC endpoints | 0 |
| Dedicated COPY role | No matching role |
| Administrator secret | No matching active secret |
| Bootstrap SQL policy | Detached |
| Runtime SQL policy | Detached |
| Redshift Terraform state | Empty |

The administrator secret's scheduled-deletion status
requires separate confirmation.

The absence of an active secret does not establish
that no scheduled-deletion record exists.

### Intentionally Retained Resources

| Resource | Purpose |
| --- | --- |
| Certified S3 serving release | Immutable source data |
| Terraform remote state | Infrastructure lifecycle records |
| DynamoDB execution journal | Persistent execution evidence |
| Existing IAM policy definitions | Future authorized deployments |
| Local acceptance evidence | Audit and incident investigation |

The execution journal remains active with deletion
protection enabled.

No permanent Redshift compute environment is required
after the experiment.

## 11. Cost Control

The infrastructure follows an explicitly authorized,
temporary deployment model.

Cost controls include:

- Bounded Redshift compute configuration.
- Redshift usage limits.
- AWS budget monitoring.
- Explicit authorization before resource creation.
- Destruction of temporary infrastructure after use.
- Retention of only the required persistent resources.

AWS budget notifications are not a hard spending cap.

Actual experiment cost remains pending billing verification.

No claim of zero AWS cost is made.

Persistent storage and journaling services may continue
to incur charges after Redshift teardown.

### Preliminary Billing Verification

Verification date: 2026-12-04 18:35 EET.

- Billing period: December 2026.
- Estimated account total: USD 0.00.
- Bill status: Pending.
- Redshift charges: Not yet reported.
- Observed budget status: Within configured budget.

Final experiment cost remains unconfirmed because
billing data may be delayed.

This preliminary observation does not block subsequent
offline development.

## 12. Evidence Management

The integration evidence includes:

- Source integrity verification results.
- Approved COPY plan fingerprint.
- Terraform deployment and teardown records.
- Original failed statement evidence.
- Transaction rollback observations.
- Verified COPY role trust policy.
- Controlled retry acceptance summary.
- Reconciliation results.
- Idempotent replay results.
- Post-teardown resource verification.

Raw operational logs and sensitive deployment evidence
must remain outside the public repository.

Do not publish credentials, secret values, private
infrastructure identifiers or authentication tokens.

The public repository should retain sanitized acceptance
summaries, reproducibility instructions and relevant
implementation references.


### Evidence Fingerprints

Local evidence verification date: 2026-12-04.

| Evidence File | SHA-256 |
| --- | --- |
| acceptance_summary.json | `8f2d1a01c6d99cd9a32ab07ebb21eb0495ce171fabb6d854a3947bfd043c16b6` |
| verified_copy_trust_policy.json | `ba0e100c9b54f0dca3483008968a1f77ea55a14af46b032c2b42c1df1be975b0` |

The acceptance summary matched all expected values.

The verified COPY trust policy evidence file was present.

These fingerprints establish the reference baseline for
subsequent evidence integrity verification.

Raw evidence files are retained locally and are not
included in the public repository.

## 13. Remaining Verification

The following items remain open:

| Item | Status |
| --- | --- |
| Revised two-phase Terraform trust binding | Pending live regression |
| Deployment role trust update permission | Pending verification |
| Generated database bootstrap execution | Pending live regression |
| Administrator secret deletion status | Pending confirmation |
| Actual AWS experiment cost | Pending billing |
| Serving publication | Next milestone |
| Publication rollback | Next milestone |

Previously accepted integration functionality should
not be redeveloped solely to reproduce existing evidence.

The remaining live reproducibility checks should be
combined with the next authorized serving publication
acceptance session where practical.

## 14. Conclusion

The controlled live AWS integration demonstrated:

- Successful ingestion of a certified Gold release.
- Persistent and concurrency-protected execution state.
- Transaction failure investigation and recovery.
- Reconciliation of 643,714 rows across six Gold tables.
- Idempotent replay without additional SQL submissions.
- Successful destruction of all 15 temporary resources.

The observed integration incident was resolved through
targeted authorization changes without modifying the
certified source release.

Subsequent implementation changes improve deployment
reproducibility and have passed local verification.

Final live regression of those changes remains required.

The project may proceed with serving publication
development while retaining these open verification
requirements.
