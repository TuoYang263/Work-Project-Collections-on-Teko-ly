# R6 — Refresh Execution (combined package A)

Baseline: `feature/nyc-v2` at `ddeaa5c8a71ebfc60302856b3044a4268f511a7e`.
This package integrates the existing candidate/state/commit/recovery and
certified delivery contracts. It does not activate a scheduler, invoke AWS,
transfer to VPS, change infrastructure, or authorize paid work.

## Controlled execution

The existing Medallion DAG remains manual, catchup disabled, max_active_runs=1.
Historical configured refresh and Gold-only backfill keep their original
routes. A controlled refresh is explicitly triggered with **only**
`{"refresh_candidate_id": "<reserved candidate ID>"}` and an exact reserved
Airflow run ID. The operator/controller must first prepare and pin all four
raw versions, then reserve the run (including DAG ID
`nyc_taxi_medallion_delta`) via RefreshStateStore. A reservation is not budget
approval; only an explicitly authorized operator may trigger the run.

The rolling window comes from the durable candidate, not DAG override fields.
The raw task retrieves all exact S3 references from durable state instead of
the historical ingestion adapter. Bronze rechecks the contract and pins before
invoking the child process and returns those actual arguments only on success.
Silver, Gold and quality-gated publication continue to use existing stages.
After publication, the DAG records those successful Bronze arguments and the
actual six-table Gold active-manifest version map under the existing
namespaced, locked run evidence record. The DAG success callback finalizes
the run. A missing, conflicting, RUNNING or FAILED receipt is not evidence of
a successful delivery.

Do not clear/re-run individual controlled DAG tasks. Use an explicitly
approved new DagRun for a terminal, reconciled failure. Use the existing
`scripts.reconciliation_airflow` inspection/apply utility when an Airflow
callback was interrupted. `reserve_failed_run_retry` requires actual failed
Airflow metadata and matching V2 FAILED evidence, no bound delivery, and an
unused new run ID. It preserves the same pinned candidate and does not trigger
the new run. Ambiguity stops execution; it does not fabricate a receipt.

## Historical predecessor and commit

The existing historical cache does not constitute a source watermark.
Before first candidate reservation, call
`register_historical_cache(store, cache_root, approved_activation_id=...,
expected_revision=...)` on its host with a verified operator-approved ID.
The exact actual cached identity is checked under its publish lock. Schema V2
represents this optional initial predecessor; schema V1 remains readable and
is used when the predecessor is absent, including after the first commit.
Do not reset or manually edit the state JSON to recover a failure.

Local coordinator functions (same filesystem host as the cache):

1. `prepare_certified_delivery(store, cache_root, source_dir, manifest_bytes,
   publication, reconciliation, expected_revision=...)` reads finalized
   execution evidence, compares the R2 manifest's exact Gold release, window
   and all six Delta version numbers, rebuilds certification, checks the active
   predecessor, and atomically binds the expected delivery. It does not activate.
2. The existing `activate_certified_release` may then be called by the authorized
   delivery operator with the recorded predecessor activation ID (None means
   genuinely empty). The certified Redshift publication predecessor must match
   a nonempty VPS cache. A recreated/empty Redshift deployment that differs from
   an existing VPS predecessor must be reconciled, not bypassed.
3. `recover_and_commit(store, cache_root, manifest_bytes=...,
   publication=..., reconciliation=...)` reads actual active cache files,
   checks the same execution lineage and certified identity, and commits
   only if all evidence matches. This holds the existing cache publication
   lock through the state CAS. It synchronizes the cache directory before
   acknowledging a possibly interrupted activation. The committed watermark
   advances once; if the old cache remains active, the decision is retry
   delivery; unknown/corrupt cache or missing evidence stops; an already
   committed active release returns IDLE.

All actors must cooperate with the same stable state/cache locks. Controlled
run records and certificate artifacts are trusted operator-owned files, not
publicly writable or cryptographically signed attestations. No automatic
retry after an unknown outcome. Do not remove lock files. On cross-host
deployment, package B must supply an authenticated transport and exclude
concurrent activation/rollback through the commit boundary. This local
coordinator does not claim distributed atomicity between VPS and WSL. In
particular, local shared filesystem flock and fsync behavior must be checked
in the real worker deployment.

## Tests and review

The new tests cover cross-year windows, exact reservation, pinned Bronze
inputs, successful receipt requirement, incorrect Gold versions, missing
lineage, explicit failed-run retry, actual local certified cache readback,
historical baseline, corruption, interruption during commit, concurrent CAS
and publication lock exclusion. Reconciliation reports and cached file
payloads in the coordinator tests are synthetic; the certification and local
filesystem operations are real. No live Spark, S3, Redshift or VPS execution
is claimed. Pure cache certification no longer imports the AWS SDK just for
the namespace ARN pattern; the original journal still exposes the same pattern.
The standalone Airflow smoke topology was updated from the obsolete BigQuery
route to actual raw ingestion and Gold publication. Execute the targeted tests in the existing WSL environment,
including Airflow integration tests:

```bash
python -m pytest -q \
  tests/test_refresh_execution.py \
  tests/test_refresh_coordinator.py \
  tests/test_refresh_dag_integration.py \
  tests/test_refresh_state.py \
  tests/test_refresh_commit.py \
  tests/test_refresh_recovery.py \
  tests/test_refresh_delivery_verifier.py \
  tests/test_refresh_candidate.py \
  tests/test_rolling_execution_contract.py \
  tests/test_execution_contract.py \
  tests/test_pipeline_runner.py \
  tests/test_run_evidence.py \
  tests/test_run_lifecycle.py \
  tests/test_run_reconciliation.py \
  tests/test_reconciliation_airflow.py \
  tests/test_serving_cache_activation.py \
  tests/test_serving_cache_contract.py \
  tests/test_serving_cache_store.py \
  tests/test_revision_aware_s3_reader.py \
  tests/test_redshift_execution_journal.py \
  tests/test_redshift_publication_plan.py \
  tests/test_redshift_sql_executor.py
```

Package B retains scheduled discovery, paid-execution authorization and
real remote certified delivery/acceptance. This package is not the final
R6 acceptance or V2.0 release audit.
