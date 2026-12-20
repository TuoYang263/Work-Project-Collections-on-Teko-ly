# NYC V2 - cross-DAG execution ownership (Batch B1.2)

## Contract

- All production writers cooperate through the existing shared Docker control
  volume and RefreshStateStore. No new state store, service or persistent lock
  file is introduced. An ownership mutation is a short revision CAS protected
  by the existing stable state lock.
- A new refresh reservation atomically records its candidate owner. The owner
  remains unchanged during raw pinning, execution retries, certification,
  durable watermark commit and ACK. A manual medallion run must reserve its
  exact DAG/run identity before starting run evidence or writing data.
- Every raw/Delta writing task checks its exact owner, active durable run
  evidence and contract. The Airflow pool `nyc_v2_data_write` has one slot;
  it limits concurrently scheduled writing tasks, not the business lifetime.
  Isolated smoke output and the V1 BigQuery DAG are outside this shared writer
  pool. The smoke DAG's independent mount and existing safety checks remain
  required.
- Existing schema 1 and 2 states are readable without migration or revision
  changes on load. A legacy pending candidate implies its exact refresh owner.
  Schema 3 serializes an explicit owner including after watermark commit. An
  idle state has no owner and can use the previous canonical schema. At
  cutover all cooperating writers must use the same code; mixed old/new
  production writers are not supported.
- Never clear tasks, mark runs successful, edit state, delete locks, or use
  direct Spark/pipeline_runner/serving publication commands against the live
  production resources outside the supported ownership protocol. This is
  cooperative single-host exclusion, not a fencing token understood by
  Spark, S3, or Terraform. An abrupt worker/host loss can leave unknown
  external side effects; never infer quiescence from a timeout.

## Cutover and testing

Keep discovery and medallion DAGs paused and ensure no existing writer or
orphaned compute is active before rolling out this change. Do not initialize
over the existing control volume. Before resuming any guarded writer, create
the pool in the existing Airflow metadata DB:

    airflow pools set nyc_v2_data_write 1 "NYC V2 shared data writers"

Run the Python tests in the existing project test environment, including the
DAG tests with the installed Airflow 2.8.1. No paid compute is necessary.
These tests use temporary state, synthetic evidence and mocked remote
adapters. Do not trigger an actual rolling refresh solely to test ownership.

## Completion and recovery

- Manual success: the DAG callback writes existing terminal run evidence;
  `release_manual_success(store, execution)` then compares the actual
  Airflow run and durable evidence before the owner CAS. If the callback is
  interrupted, use this same function only after authoritative success is
  visible and any ambiguous external writers have been reconciled. A failed
  manual run retains its owner; failure is not permission to unlock.
- Controlled failure: `reserve_failed_run_retry` requires the reconciled
  FAILED record, a new run identity and a trusted quiescence verifier for
  the old run. This release adds the required verification boundary, not a
  process-quiescence discovery service.
- Controlled success: `release_completed_refresh` requires the matching
  committed identity, a verified ACK of the actual active cache, and a
  trusted cleanup verifier returning the exact candidate only after actual
  owned resources have been verified absent (or proven never acquired).
  Neither ACK nor commit alone releases ownership. Discovery reports
  `RECOVERY_REQUIRED` after a retained committed owner is acknowledged;
  it cannot create a successor. For an active manual owner it reports
  `OWNER_BUSY`. No new candidate is created on either path.
- The complete unattended orchestrator, actual resource/quiescence adapters,
  and failed-manual recovery workflow are still to be integrated in the
  planned Batch B runtime. Until then keep scheduled paid execution disabled.
  Do not substitute dummy success callbacks or a force-unlock. Synthetic
  callbacks in tests are intentionally not production cleanup evidence.
