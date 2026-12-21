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
Before first candidate reservation, use the existing authenticated
`scripts.refresh_ssh_transport observe` and `bind-initial` operator commands.
Review the complete observed DeliveryIdentity, not just its activation ID.
The receiver rejects observation while a delivery reservation is held.
Schema V2 represents the optional initial predecessor; schema V1 remains
readable and is used when the predecessor is absent, including after the
first commit. Do not reset or manually edit the state JSON to recover a failure.

The scheduler and controlled recovery share one delivery path:

1. `SSHTransport.deliver` delegates to `refresh_remote_publisher.deliver_candidate`.
   It checks the finalized execution evidence, exact Gold release, logical
   window, all six Delta versions and certification; then CAS-binds the
   expected delivery before activation.
2. The authenticated receiver calls `publish_remote_bound`. It validates the
   full VPS predecessor separately from the Redshift publication predecessor.
   A new empty temporary warehouse does not imply an empty VPS cache.
   A durable reservation excludes competing activation and rollback while
   certification, activation and verified readback complete.
3. `commit_and_acknowledge_delivery` commits the exact independently verified
   delivery using state CAS and acknowledges that same cache reservation.
   The receiver releases the reservation only after verifying the committed
   identity and actual active cache. Retry of an already committed candidate
   acknowledges only; it does not restage or republish. Missing or corrupt
   evidence or an unexpected identity stops execution.
4. `release_completed_refresh` reconciles acknowledgment and owned-resource
   cleanup before releasing Execution Ownership. The watermark does not
   roll back when acknowledgment is lost.

Manual observation, historical adoption and exact-candidate delivery/recovery
remain available through the existing authenticated SSH CLI; they do not
provide a second publication protocol or bypass execution authorization.
The old local-only coordinator and separate raw-preparation/REST-trigger
operator entry points are retired. Automatic admission and child triggering
belong to `refresh_runtime.prepare_and_trigger`, with the existing policy,
identity, remote-pin and exact-child checks.

All actors must cooperate with the same stable state/cache locks. Controlled
run records and certificate artifacts are trusted operator-owned files, not
publicly writable or cryptographically signed attestations. No automatic
retry after an unknown outcome without exact reconciliation. Do not remove
lock files or reservations manually. The authenticated transport and durable
reservation bridge the state and cache hosts; this is not distributed atomic
commit. Host-level flock and fsync behavior still require deployment evidence.

## Tests and review

The tests cover cross-year windows, exact reservation, pinned Bronze inputs,
successful receipt requirement, incorrect Gold versions, missing lineage,
explicit failed-run retry, serialized SSH delivery, verified cache readback,
historical baseline, corruption, interruption during commit, concurrent CAS,
publication lock exclusion and acknowledgment replay. Reconciliation reports
and cached file payloads in the delivery integration tests are synthetic;
serialization, certification, reservation and local filesystem operations
are real. The SSH subprocess is replaced with an in-process receiver.
No live Spark, S3, Redshift or VPS execution is claimed. Pure cache certification
no longer imports the AWS SDK just for the namespace ARN pattern; the original
journal still exposes the same pattern.
The standalone Airflow smoke topology was updated from the obsolete BigQuery
route to actual raw ingestion and Gold publication. Execute the targeted tests in the existing WSL environment,
including Airflow integration tests:

```bash
python -m pytest -q \
  tests/test_refresh_execution.py \
  tests/test_refresh_delivery_integration.py \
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
