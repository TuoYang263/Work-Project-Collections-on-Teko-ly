# NYC Mobility Intelligence

[Explore the live dashboard](https://nyc-taxi.opik.net/) · [Architecture](airflow_pipeline/docs/NYC_V2_ARCHITECTURE.md) · [Engineering evidence](#validation-and-results)

Explore historical taxi demand across New York City: where trips start and end,
how demand changes over time, and how the underlying data is prepared and delivered.

The project also shows the engineering behind the dashboard — from versioned
source files and data quality checks to reliable publication, recovery and deployment.

**7.8 million pickups · 92 days of certified data · 99.86% mapped to taxi zones**

*August–October 2026 data release, captured on 23 December 2026.
Source: [NYC Taxi & Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
This is historical trip data, not live taxi availability.*

![NYC Mobility Explorer dashboard with trip metrics and certified data window](airflow_pipeline/docs/images/mobility-overview-2026-12-23.png)

**Project status:** V2.0 release candidate. The public serving application is deployed,
and application deployment and rollback have been verified. Final live automated
data refresh acceptance is still pending.

## What you can explore

- **Mobility Explorer:** compare pickup and dropoff demand by taxi zone, view
  daily trends and replay historical demand at selected intervals.
- **Operations Center:** inspect certified cache information, publication
  history, recorded pipeline runs and documented recovery cases.

![Geographic demand by taxi zone](airflow_pipeline/docs/images/geographic-demand-2026-12-23.png)

The Operations Center makes the data release visible: the captured cache contains
six Gold tables, seven Parquet files and 634,758 aggregate rows. The interface
distinguishes historical certification evidence from current pipeline status.

<details>
<summary>More product screenshots</summary>

**Demand trends**

![Daily pickup trends](airflow_pipeline/docs/images/demand-trends-2026-12-23.png)

**Historical demand replay**

![Pickup demand playback](airflow_pipeline/docs/images/historical-demand-replay-2026-12-23.webp)

**Certified cache**

![Certified data and check status](airflow_pipeline/docs/images/operations-certified-cache-2026-12-23.webp)

Quality gate evidence is unavailable in this captured view; current pipeline
status is unknown.

**Execution history**

![Recorded pipeline runs](airflow_pipeline/docs/images/operations-execution-history-2026-12-23.webp)

The historical 13 December snapshot contains six recorded runs, three publication
events and two documented incidents, not a complete live execution inventory.

**Publication and rollback**

![Historical A to B to A publication sequence](airflow_pipeline/docs/images/operations-publication-history-2026-12-23.png)

**Documented incidents**

![Recorded COPY permission failure and interrupted rollback recovery](airflow_pipeline/docs/images/operations-documented-incidents-2026-12-23.webp)

The historical publication sequence and recovery cases are described in the
[Redshift acceptance report](airflow_pipeline/docs/nyc_v2_r45e_publication_acceptance.md).
All product screenshots were captured on 23 December 2026.

</details>

## Engineering highlights

| Design decision | Why it matters |
| --- | --- |
| Temporary Redshift and cached DuckDB serving | Dashboard queries do not require a continuously running cloud warehouse. |
| Source-version discovery and a rolling three-month window | Unchanged inputs skip paid processing; changed inputs can be recomputed using existing quality checks. |
| Immutable releases and atomic cache activation | A failed delivery does not require replacing the previous valid cache with partial data. |
| Durable execution ownership and watermark recovery | An interrupted workflow can reconcile the exact candidate rather than blindly rerun it. |
| Independent data and application releases | A failed application upgrade can restore the previous images without rolling back the active dataset. |

## System architecture

![Data path from NYC TLC through S3, Airflow, Spark and Redshift to the VPS dashboard](airflow_pipeline/docs/images/system-architecture.svg)

The platform uses Airflow for orchestration, PySpark and Delta Lake for batch
transformation, and temporary Redshift Serverless for reconciliation and
publication. Certified Parquet is delivered to a Hetzner VPS, where FastAPI
and DuckDB serve a Streamlit dashboard over HTTPS.

Airflow owns the refresh lifecycle, including the reserved child run and delivery
controller. The WSL execution host must be online for scheduling and cleanup.
The VPS can serve its certified cache without the execution host or warehouse
running.

See [architecture and state ownership](airflow_pipeline/docs/NYC_V2_ARCHITECTURE.md)
for transaction boundaries, deployment topology and trade-offs.

## Data refresh and recovery

![Refresh lifecycle from source discovery to safe activation and watermark commit](airflow_pipeline/docs/images/refresh-lifecycle.svg)

Discovery checks for new or revised source files before admitting paid work.
For an authorized changed window, the reserved Airflow child processes Bronze,
Silver and Gold. The parent reconciles and certifies the release, verifies
temporary resource cleanup and delivers the new cache.

The warehouse predecessor and VPS cache predecessor are separate identities.
The watermark advances only after verified delivery; cleanup and acknowledgment
are required to release ownership. An unknown outcome blocks new work until
the exact candidate is reconciled. This is a recoverable cross-host protocol,
not a distributed atomic transaction.

[Refresh contract](airflow_pipeline/docs/nyc_v2_refresh_execution.md) ·
[Execution ownership](airflow_pipeline/docs/nyc_v2_execution_ownership.md) ·
[Runtime authorization](airflow_pipeline/docs/nyc_v2_execution_authorization.md)

## CI/CD and deployment

![Controlled CI/CD with explicit approval, health checks and exact-image rollback](airflow_pipeline/docs/images/controlled-cd.svg)

A normal push runs CI. Deployment requires owner approval for a green exact
commit. The tested API and frontend images are published to GHCR using immutable
registry digests, then deployed through the existing VPS release gateway.

If a candidate fails, the gateway restores the previous images and verifies
their health. A verified rollback still reports the candidate as failed.
Application deployment does not trigger Airflow, Terraform or data publication.

![Successful serving release in GitHub Actions on 23 December 2026](airflow_pipeline/docs/images/serving-deployment-2026-12-23.webp)

[CI workflow](../../.github/workflows/nyc_v2_incident_tests.yml) ·
[Release runbook](release/README.md) ·
[Successful deployment](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51322993363) ·
[Verified rollback](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51321485521)

## Validation and results

| Area | Verified evidence |
| --- | --- |
| Bronze ingestion | [Isolated January 2024 smoke run](airflow_pipeline/docs/nyc_v2_bronze_smoke_runtime.md): 2,964,624 rows, 21 columns. |
| Redshift publication | [5 December acceptance](airflow_pipeline/docs/nyc_v2_r45e_publication_acceptance.md): real A/B publication, stale predecessor rejection, rollback and teardown. |
| Serving | Public cached dashboard acceptance on 17 December; 23 December captures show 7,816,493 pickups across 92 days, with six Gold tables in the verified cache. |
| Refresh lifecycle | Implementation and scoped offline CI; final live policy-bound refresh still requires acceptance. |
| Application CI/CD | [Ordinary CI](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51320234936), [failed candidate with verified rollback](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51321485521), and [successful deployment](https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly/actions/runs/51322993363) on 23 December at commit `a65076bc`. |

These checks cover different parts of the platform. Isolated smoke tests,
historical publication results and application deployment do not establish a
complete unattended end-to-end refresh or current site availability.
See the [operations runbook](airflow_pipeline/docs/NYC_V2_OPERATIONS_RUNBOOK.md)
for the remaining acceptance evidence.

## Getting started

Clone the project branch and run the offline application release contract tests:

```bash
git clone --branch feature/nyc-v2 https://github.com/TuoYang263/Work-Project-Collections-on-Teko-ly.git
cd Work-Project-Collections-on-Teko-ly/Projects/NYC-Taxi-Pipeline
python3 -m unittest discover -s release -p 'test_*.py'
```

These tests do not deploy, start Airflow or contact AWS. The
[root CI workflow](../../.github/workflows/nyc_v2_incident_tests.yml) defines
the dependency-specific test environments. Read the runbook before configuring
a runtime or running cloud integration tests.

<details>
<summary>Repository layout</summary>

| Path | Contents |
| --- | --- |
| `airflow_pipeline/dags/` | Discovery, medallion and legacy/test DAGs |
| `airflow_pipeline/scripts/` | Transformations, refresh control, publication, serving and diagnostics |
| `airflow_pipeline/tests/` | Offline and targeted integration tests |
| `airflow_pipeline/docs/` | Architecture, contracts, diagrams and evidence |
| `infra/` | Cloud execution journal and temporary Redshift infrastructure |
| `streamlit_app/v2/` | Mobility Explorer and Operations Center |
| `release/` | Controlled application release CLI, gateway and tests |
| `docker-compose*.yaml` | Development, runtime and serving configurations |

The original Airflow/BigQuery pipeline and dashboard remain in the repository.
The V2 runtime overlay and controlled release procedure are separate from
the legacy jobs and Makefile publish targets.

</details>

## Documentation

- [Architecture and ownership](airflow_pipeline/docs/NYC_V2_ARCHITECTURE.md) — components, consistency and cost trade-offs.
- [Operations runbook](airflow_pipeline/docs/NYC_V2_OPERATIONS_RUNBOOK.md) — recovery, credentials, resource cleanup and final acceptance.
- [Gold quality contract](airflow_pipeline/docs/gold_quality_contract.md) — data validation.
- [Redshift infrastructure](infra/redshift_serverless/README.md) and [cloud integration evidence](infra/redshift_serverless/redshift_cloud_integration_acceptance.md).
- [Controlled serving releases](release/README.md) — image deployment, health checks and rollback.
- [Diagram sources](airflow_pipeline/docs/diagrams/README.md) — editable Graphviz files and rendering commands.

Earlier ADRs, research notes and milestone evidence are preserved under
`airflow_pipeline/docs/`; they do not override the current implementation.

## Limitations and next steps

The current setup is a portfolio-scale platform: one execution host and one
serving VPS, with historical data and no high-availability guarantee.
Final V2.0 acceptance includes live policy-bound refresh, credential renewal,
cleanup and actual cost evidence, current regression and public HTTPS checks.

After V2.0 release, V2.1 will focus on structured observability, incident replay,
a read-only AI investigator and bounded evaluation-driven improvement.
These features are not part of the current deployment.
