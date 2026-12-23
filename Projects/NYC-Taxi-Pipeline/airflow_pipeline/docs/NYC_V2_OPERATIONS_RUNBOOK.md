# NYC V2.0 — Operations runbook

Baseline: `a65076bc7503e533786d7ff0256dbf0791121c5c`, 2026-12-23.
This is the navigation and decision layer for the existing specialized
runbooks, not another scheduler, recovery protocol or authorization.

## 1. Start with read-only checks

Use the existing project directory and approved runtime environment.
Do not start cloud compute merely to check health.

| Check | Evidence |
| --- | --- |
| Code and CI | `git status --short --branch`, `git rev-parse HEAD`, CI for exact pushed SHA |
| Airflow | Scheduler/worker health, DAG pause state, running/queued tasks; exact child/run identity |
| Durable state | Actual shared control/Delta mounts, state revision, owner, pending candidate, committed delivery; inspect inside the existing container |
| VPS | Gateway status, container health, certified data identity, dashboard data window and HTTPS |
| AWS | Authorized read-only inventory, role and billing checks; compare owned stack versus retained shared assets |

From the NYC project directory, read the release CLI status only when the
pushed commit is green and the existing verified SSH path is available:

```bash
python3 release/release_cli.py status
```

This is not a release command. It verifies application configuration and live
image identity; verify the data window separately. Do not expose output
containing private paths, raw logs or identifiers unnecessarily.

For the existing configured worker, inspect state without printing its payload:

```bash
docker exec nyc-taxi-pipeline-airflow-worker-1 python -c 'from scripts.refresh_state_store import RefreshStateStore; s=RefreshStateStore().load(); print("revision", s.revision, "owner_present", s.effective_owner is not None, "pending_present", s.pending is not None, "committed_present", s.committed is not None)'
```

Use the actual worker container name if it differs. A missing state or
unreachable host is unknown, not an idle or healthy indicator.

## 2. Refresh, policy and workload identity

Read [runtime authorization and preflight](nyc_v2_execution_authorization.md)
(section B5), [execution ownership](nyc_v2_execution_ownership.md) and
[certified delivery](nyc_v2_refresh_execution.md). The latest B4/B5 runtime
and current DAG govern the automatic path; earlier sections describe the
incremental implementation history.

- Preserve the initialized external control and Delta volumes. Never use
  `compose down -v`, reset the watermark or rerun the historical volume
  migration as a recovery shortcut.
- Use the existing base/override plus runtime Compose overlay for the
  automatic worker, not a mixture with the manual dev overlay.
- Keep the operator-approved policy, private AWS identity provider files
  and dedicated restricted SSH delivery key outside the repo. Use verified
  host keys. Do not reuse the interactive administrator's AWS session or
  require unlocking a human SSH agent for each automatic refresh.
- In the configured worker, `python -m scripts.refresh_runtime_preflight`
  is local-only. `--aws` requests scoped STS identity and requires existing
  authorization; actual renewal and effective permissions need separate
  evidence. Do not publish private output.
- Confirm the approved scope, interval, timeout, inventory, emergency
  cleanup owner and budget before enabling new paid admission. The DAG
  is paused by default; enabling a policy is not proof of accepted runtime.

A normal changed candidate uses the existing parent DAG and reserved child.
Do not trigger a second child, clear production tasks, force a success or
manually provision another warehouse to recover an unknown attempt.

## 3. Handling failures

| Symptom | Response |
| --- | --- |
| No change | Confirm skip result and unchanged committed identity. No paid ETL or Terraform work is necessary. |
| Source ambiguous or unavailable | Preserve committed data; inspect discovery evidence. Do not start a paid run on incomplete source identity. |
| Owner busy, lost child response, or unknown terminal state | Stop competing admission. Reconcile exact Airflow metadata, durable run evidence and external processes. Timeout alone does not establish quiescence. |
| Quality/reconciliation/certification failed | Do not activate candidate or advance watermark. Retain the last certified release and original evidence; inspect the owned cleanup path. |
| Temporary Redshift failure or incomplete cleanup | Inspect state, resource ownership, lifecycle evidence and actual AWS inventory. Use scoped cleanup under approved policy only. The [Redshift runbook](../../infra/redshift_serverless/RUNBOOK.md) governs historical manual operations; it is not a command to rerun Terraform during recovery. |
| Cache delivery interrupted or predecessor disagrees | Preserve reservation, candidate and old valid data. Check full VPS delivery identity independently of Redshift predecessor. Resume the authenticated certified-delivery protocol only after reconciliation. |
| Watermark committed but ACK missing | Preserve committed identity; use exact committed ACK recovery without restaging, recomputing or republishing. Release ownership only after durable cleanup and ACK proof. |
| Application release interrupted | Inspect actual gateway journal, image IDs and CI deployment record. Follow the [controlled CD runbook](../../release/README.md) with the original authorized commit; no new candidate on uncertain outcome. |
| WSL or VPS offline | Treat observations as unavailable/stale. Check possible running cloud resources when access returns; don't assume an all-done task ran after power loss. |

For a stop request, prevent new discovery/admission with the approved pause
and policy controls. Do not stop a still-needed recovery worker arbitrarily:
pausing a DAG does not cancel active work, and disabling new admission does
not prove side effects have stopped. Reconcile ongoing work and cleanup
before maintenance. Never clear ownership or bypass a safety gate.

## 4. Application release and rollback

![Controlled application release and rollback](images/controlled-cd.svg)

Use the existing [release CLI and fixed gateway procedures](../../release/README.md).
A normal push runs CI only. After green exact-commit CI, an explicit
operator-triggered release may publish tested images to GHCR and deploy by the
existing WSL SSH route. Hold the operator session open until the result is
reported. Docs-only changes do not require a serving image deployment.

The gateway has a narrow privileged interface, root-owned configuration and
a pending journal; no extra Docker group privileges, broad SSH or arbitrary
passwordless sudo are needed. Do not manually recreate services with local
development tags after controlled CD. Verify public HTTPS, API readiness,
frontend HTTP, actual images and active data identity after authorized change.
Retain rollback images; do not prune blindly.

### December 23 evidence

Exact source revision: `a65076bc7503e533786d7ff0256dbf0791121c5c`.

| Evidence | Observed result |
| --- | --- |
| [Ordinary CI 51320234936](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51320234936) | Airflow, API/cache and UI jobs successful; image publishing and VPS deployment skipped |
| [Release 51321485521](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51321485521) | Deployment job correctly reported candidate failure; actual job log reports previous image IDs and HTTP smoke verified |
| [Release 51322993363](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51322993363) | Deployment job successful; actual job log reports verified serving deployment and HTTP smoke |

These Actions records prove the reported outcomes at the time, not the
current VPS state or completion of the R6 data lifecycle.

## 5. Storage, security and cost hygiene

- Retain active, previous rollback, pending and all evidence-referenced
  immutable releases, the control volume and Delta versions required for
  recovery. Inspect disk capacity and growth on both hosts before admission.
  Do not invent a retention policy or delete referenced artifacts to save space.
- Keep operator backups of durable control/evidence, required cache artifacts
  and deployment state. Use an isolated location for restore checks; never
  overwrite live state with an old backup. Record the backup identity and
  restore validation. Backup schedule and final restore evidence must be
  checked rather than assumed.
- Keep AWS/SSH credentials, private logs, Terraform plans/state, environment
  files and private incident archives out of Git, public UI and CI output.
  Verify any earlier credential exposure was remediated, including revoked
  or rotated credentials where needed; deleting a file is not revocation.
- Check appropriate AWS inventory and billing, including temporary Redshift,
  managed secrets, snapshots, persistent object/journal charges and network
  transfers. Budget alerts and approval deadlines are not spending caps.
  Preserve approved persistent S3/DynamoDB assets; do not delete them
  as part of temporary-stack cleanup.
- Maintain existing SSH/firewall restrictions, read-only serving mounts,
  loopback frontend binding and HTTPS. Verify certificate expiry, actual
  renewal and proxy behavior using the existing host configuration. A prior
  dry-run is not actual renewal evidence. The public domain is
  https://nyc-taxi.opik.net/. On 23 December the owner supplied screenshots
  showing the dashboard loaded at this domain. An independent cloud browser
  received HTTP 403 at the domain; the earlier direct-IP certificate mismatch
  is not evidence that the domain certificate is invalid. Verify the actual
  public domain certificate, renewal and availability from an authorized
  client before final acceptance; do not bypass certificate warnings.

## 6. Handover to final acceptance (Batch D)

This checklist records remaining evidence categories, not new release gates.
Reconcile historical and current evidence against the approved Roadmap:

- [ ] Consolidated current regression and exact source revision.
- [ ] Actual authorized rolling refresh lifecycle (or approved controlled
  equivalent), no-change and simulated cross-year/revision/recovery evidence.
- [ ] Exact source pins, child evidence, Gold/Redshift reconciliation and
  certified release, cleanup proof, VPS readback, watermark/ACK/owner release.
- [ ] Workload credential renewal, scoped IAM, prior exposure remediation,
  actual inventory and costs; retain persistent assets.
- [ ] Current public dashboard window, deployed revision, security and actual
  certificate-renewal evidence. Reuse verified CD rollback records if still valid.
- [ ] Local/remote status, documentation and limitations reviewed; explicit
  approval for formal merge/tag/release.

Do not treat unchecked items as defects if equivalent evidence already
exists; locate it and verify its current applicability. Do not add V2.1
features or repeat paid runs only to reproduce previously accepted evidence.
