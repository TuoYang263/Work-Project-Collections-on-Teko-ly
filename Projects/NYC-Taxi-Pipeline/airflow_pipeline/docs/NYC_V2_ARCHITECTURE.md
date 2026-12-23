# NYC V2.0 — Architecture and engineering boundaries

Baseline: `feature/nyc-v2`, `a65076bc7503e533786d7ff0256dbf0791121c5c`,
2026-12-23. Implementation reference, not final release certification.

## Deployment topology and responsibilities

| Domain | Runtime / components | Responsibility |
| --- | --- | --- |
| Execution host | WSL Docker Compose, Airflow scheduler/worker, Celery, Redis, metadata database, local Spark/Delta | Discover sources, execute and reconcile jobs; must be powered on |
| Durable local state | External `nyc-v2-control` and `nyc-v2-delta` Docker volumes | Refresh state, run evidence, exact ownership and Delta versions |
| AWS | Versioned S3, persistent DynamoDB execution journal, Terraform-managed temporary Redshift Serverless | Pin and stage data, load/reconcile/publish, export certified data; release temporary resources |
| VPS | Restricted SSH receiver, immutable certified cache, FastAPI + DuckDB, Streamlit, HTTPS reverse proxy | Receive and activate exact releases; serve historical analytics without warehouse SQL |
| Application delivery | Repository-root GitHub Actions, GHCR, WSL release CLI, fixed privileged VPS gateway | Build/test versioned application images and deploy only when authorized |

![System architecture](images/system-architecture.svg)

The diagram follows the data path and shows logical relationships, not a proof
of 24/7 execution. Airflow owns the delivery controller as part of the refresh
lifecycle. Application delivery is shown separately in the
[operations runbook](NYC_V2_OPERATIONS_RUNBOOK.md#4-application-release-and-rollback). Airflow is the sole data scheduler.
V2 serving is cached; its API has no published host port and the
frontend binds to loopback port 8502 behind the existing reverse proxy.
The same certified cache and operations-history artifact are mounted read-only
by the serving API. Application CD does not own those artifacts.

## Data lifecycle

![Refresh lifecycle](images/refresh-lifecycle.svg)

1. `nyc_taxi_refresh_discovery` runs daily at 06:00 UTC when unpaused; the DAG
   is paused on creation, has one active run, and does not catch up. The
   Monday UTC interval requests additional content verification.
2. Discovery compares the latest eligible consecutive three logical months and
   the required previous-month dependency against the committed watermark.
   Pins represent exact raw object versions. New source revisions or a
   changed window require appropriate upstream recomputation; Gold-only
   backfill is not raw revision recovery. No-change skips paid processing.
3. `refresh_runtime.prepare_and_trigger` admits only policy-allowed work
   under the existing owner, prepares exact raw inputs, and triggers the
   `nyc_taxi_medallion_delta` child once for the candidate's reserved run ID.
   The child itself remains unscheduled. The historical settings file is
   not the automatic rolling-window configuration.
4. Bronze, Silver and Gold use the existing transformation and quality
   contracts. Actual successful child lineage and six Gold table versions
   are recorded before certification.
5. The parent certifies the Redshift release using scoped infrastructure,
   execution journal, reconciliation and publication controls.
   A certificate binds the exact immutable artifacts; it is not an
   assertion that every possible failure has been tested.
6. `complete_refresh` is an all-done task. For authorized owned temporary
   resources it evaluates cleanup even on upstream failure. The success
   path requires durable cleanup proof before delivering the certified cache.
   A failed upstream run remains failed and retains the owner.
7. The authenticated receiver validates the full expected delivery and VPS
   predecessor, stages immutable data, reserves activation and performs
   verified readback. The committed watermark advances only on exact
   verified delivery. ACK and cleanup proof are required before ownership
   release. Lost ACK recovery uses the committed delivery, not a new ETL.

## Ownership and consistency

| State | Authoritative owner | Guard |
| --- | --- | --- |
| Candidate, watermark, execution owner | `RefreshStateStore` on control volume | Revision compare-and-swap and stable file lock |
| Child task lifecycle | Airflow metadata + durable run evidence | Exact DAG/run ID, terminal evidence and stage lineage |
| Raw and Gold input identity | S3 VersionId / source pins and Delta manifests | Exact revision and table version checks |
| Redshift publication | Redshift release-scoped publication and durable execution journal | Reconciliation, publication predecessor and recorded lifecycle |
| VPS active data | Cache activation store and delivery reservation | Manifest integrity, independent VPS predecessor, activation CAS and readback |
| Application release | Root-owned gateway deployment journal | Immutable registry manifest/config identity, local image IDs, smoke and rollback |

Redshift predecessor, VPS data predecessor and application image predecessor
are separate identity domains. A newly provisioned empty Redshift warehouse
does not imply an empty cache. Publication is not a distributed atomic
transaction; durable intermediate state and reservation/ACK support
reconciliation after interruption. Never manually rewrite these identities.

Each query pins a certified release through the serving cache contract;
DuckDB reads the certified aggregate Parquet. Do not equate application
health with data freshness or globally atomic dashboard-wide queries.
Serving image rollback restores application images, not the data watermark.

The shared one-slot Airflow writer pool limits concurrent writing tasks;
durable execution ownership spans the business lifetime, including
cleanup and ACK. Neither protects an unauthorized writer outside the
protocol. An abruptly lost host may leave external effects unknown.

## Engineering trade-offs

- Full-window recomputation reuses the established Spark/Delta quality
  contracts instead of introducing a complex incremental merge system.
- Temporary warehouse resources and cached serving reduce unnecessary
  cloud work; persistent S3 and DynamoDB evidence are deliberately retained,
  and still incur potential storage/request costs.
- The existing Celery runtime is retained; no additional scheduler, compute
  cluster, orchestrator or general state service is introduced.
- WSL and a single VPS are operational constraints, not high availability.
  The scheduler, recovery and emergency cleanup cannot be guaranteed
  while the execution host is off.
- Controlled CD uses exact tested Linux/amd64 image archives and immutable
  registry references. It verifies portable config identity separately from
  daemon-local IDs (Docker image stores differ). A failure restores exact
  saved previous images; unknown outcomes block blind retries.

## Safety and scope

The runtime contract requires renewable, scoped workload credentials, separated
from interactive developer login. Worker preflight validates configuration
and actual assumed roles when explicitly requested; that does not prove
effective IAM permissions or credential renewal. Policy/timeout controls
are not hard monetary caps. See the [operations runbook](NYC_V2_OPERATIONS_RUNBOOK.md)
for authentication, recovery, evidence and acceptance boundaries.

Existing historical ADRs and milestone documents remain as historical
engineering evidence. V2.1 will add private operations, incident replay,
an AI investigator and bounded evaluation-driven prompt adaptation only
after formal V2.0 release. These features are not V2.0 acceptance gates.
