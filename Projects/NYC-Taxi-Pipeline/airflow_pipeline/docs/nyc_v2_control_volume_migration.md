# NYC V2 — single-host control volume migration

The refresh state and the V1/V2 run evidence must share a Docker-managed
filesystem. WSL/Windows bind mounts do not guarantee exclusion between host
and container flock calls. Keep the existing Delta volume, Postgres, Redis,
serving services and cloud resources unchanged. This migration does not add
a new publication protocol or authorize a refresh.

## One-time maintenance procedure (existing local dev stack)

- Finish all active DAG runs and tasks; pause data-processing/refresh DAGs
  for the maintenance window. Ensure no WSL direct operator, CLI one-off,
  external task submitter, or other writer is running. Do not start any
  Airflow service or operator until the procedure finishes.
- Apply the patch from the repository root; run the targeted tests:
  from `airflow_pipeline`, execute
  `python -m pytest -q tests/test_control_volume_migration.py tests/test_refresh_state.py tests/test_run_evidence.py`.
- From the NYC-Taxi-Pipeline directory, execute
  `python airflow_pipeline/scripts/migrate_control_volume_launcher.py --execute 9`
  for the observed committed revision 9. If the state has advanced or a
  pending candidate exists, STOP and reconcile; do not guess a revision.
  The script uses the exact Compose project/files recorded on the worker,
  including its existing temporary overlays; it does not display credentials.
  The launcher inherits required AWS variables from the existing worker without printing or refreshing them. If interpolation fails, stop. The helper imports are checked before stopping services. The migration itself uses no AWS API.
- It stops the existing Airflow services only, rejects active runs/tasks,
  verifies the committed-state and full tree SHA-256, copies all regular
  files and directories (including lock files) to a fresh external
  `nyc-v2-control` volume, checks bytes/tree, and tests inter-container lock
  contention and release. It sets native volume ownership to the common
  running Airflow UID/GID and permissions to 0700 (directories) / 0600
  (files) rather than copying synthetic Windows permissions.
- It preserves the original control tree as
  `airflow_pipeline/data/control.pre-volume-<UTC timestamp>`, places a
  migration marker at the former host path, and recreates only previously
  running Airflow services with the same Compose files and the existing images.
  Other services, data, and infrastructure are left unchanged.
- Verify independently after startup (both commands should show the same
  committed identity and revision and no pending candidate):

  ```bash
  for service in airflow-worker airflow-scheduler; do
    c="nyc-taxi-pipeline-$service-1"
    docker inspect -f '{{range .Mounts}}{{if eq .Destination "/opt/airflow/data/control"}}{{.Type}} {{.Name}} {{.RW}}{{end}}{{end}}' "$c"
    docker exec "$c" python -c 'from scripts.refresh_state_store import RefreshStateStore; s=RefreshStateStore().load(); print(s.revision, s.committed.candidate_id, s.pending is None)'
  done
  ```

  Check container health before allowing data work to resume. Keep the backup
  until acceptance. Do not remove the marker or run production state-changing
  commands directly in WSL; use the Airflow container or the same V2 Compose
  stack. Always include `docker-compose.nyc-v2-dev.yaml` in that stack.
  The marker is an accidental-use guard, not an access-control boundary.

## Failure / recovery

If any stage fails, keep the original directory or retained backup and the
new volume (even if incomplete). Do not use `initialize()`, remove lock files,
delete the volume, or start the old containers blindly. Inspect the error,
current mounts, active runs, source/backup and state SHA-256. Before cutover,
the original tree remains authoritative. After cutover, once any new
state/evidence has been written, the new volume is authoritative; never
restore a stale pre-migration watermark. Recovery must explicitly reconcile
the state and evidence before re-enabling writers.

The external volume is not removed by normal Compose down; protect it from
manual removal/pruning and include its contents in operational backups.

Scope: this resolves the single-host control filesystem/lock boundary. It
does not by itself serialize entire cross-DAG Delta, AWS, or publication
operations, renew credentials, or establish unattended runtime acceptance.
