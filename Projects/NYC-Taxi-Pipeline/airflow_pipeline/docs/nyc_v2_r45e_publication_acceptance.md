# NYC V2 — R4.5E Publication and Rollback Acceptance

## Acceptance checkpoint

- Date: 2026-12-05
- Branch: feature/nyc-v2
- Implementation commit: 434a25e
- Environment: AWS Redshift Serverless, eu-central-1
- Publication and rollback: PASS
- Acceptance summary SHA-256: `ade5f3eb270b8598dd486fc7d3073b97e62627bfe5f2581f546a948c05adf7db`

## Regression verification

- Publication and rollback tests: 55 passed
- Redshift regression tests: 234 passed

## Cloud acceptance

| Verification | Result |
|---|---|
| Release A load and reconciliation | PASS |
| Release A publication | PASS |
| Idempotent publication replay | PASS |
| Release B load and reconciliation | PASS |
| Release B publication | PASS |
| Stale predecessor rejection | PASS |
| Fresh rollback reconciliation | PASS |
| Rollback to Release A | PASS |
| Three distinct activation identities | PASS |
| Interrupted rollback recovery | PASS |

## Recovery findings

The initial COPY operation failed because the runtime database
identity lacked the required ASSUMEROLE permission for COPY
using the default IAM role.

The original failed journal record was preserved. A controlled,
authorized retry completed the loading and publication sequence.

An interrupted rollback was subsequently recovered after
checking the existing execution evidence.

## Infrastructure closure

- Terraform: 15 resources destroyed.
- Remaining serving Terraform state: empty.
- Redshift namespaces and workgroups: none.
- Redshift usage limits and snapshots: none.
- Recovery points: zero, verified through AWS Console.
- Temporary COPY role: absent, verified through AWS Console.
- Temporary runtime Redshift statements removed.
- Database bootstrap policy detached by the operator.
- Persistent DynamoDB journal retained with deletion protection.
- Both certified S3 releases retained.

## Limitations

- Actual AWS billing amount was not independently reconciled.
- Raw execution logs remain in private local evidence storage.
- This checkpoint does not constitute final NYC V2.0 acceptance.

## Next milestone

R5 — Serving API, cache and minimum viable Dashboard.

Deferred architecture extensions remain outside the current scope.
