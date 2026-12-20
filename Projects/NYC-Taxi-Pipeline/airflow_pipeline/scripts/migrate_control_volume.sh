#!/usr/bin/env bash
# One-time LOCAL migration. Do not execute with any WSL/direct writers active.
set -Eeuo pipefail

fail() { printf 'STOP: %s\n' "$*" >&2; exit 1; }
[[ $# == 2 && $1 == --execute && $2 =~ ^[0-9]+$ ]] ||
  fail 'Usage: bash airflow_pipeline/scripts/migrate_control_volume.sh --execute EXPECTED_REVISION'
REVISION=$2
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
PROJECT=nyc-taxi-pipeline
WORKER="${PROJECT}-airflow-worker-1"
VOLUME=nyc-v2-control
SOURCE="$ROOT/airflow_pipeline/data/control"
SCRIPTS="$ROOT/airflow_pipeline/scripts"
MARKER="$SOURCE/.control-volume-migrated"
BACKUP="$SOURCE.pre-volume-$(date -u +%Y%m%dT%H%M%SZ)"

[[ -d $SOURCE && ! -L $SOURCE && ! -e $MARKER && ! -e $BACKUP ]] ||
  fail 'Original control directory missing, unsafe, or already migrated'
[[ $(docker inspect -f '{{.State.Running}}' "$WORKER") == true ]] ||
  fail 'Expected existing worker to be running'
[[ $(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project" }}' "$WORKER") == "$PROJECT" ]] ||
  fail 'Unexpected Compose project'
[[ $(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project.working_dir" }}' "$WORKER") == "$ROOT" ]] ||
  fail 'Run this from the same project checkout that started Airflow'
IFS=, read -r -a FILES <<< "$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project.config_files" }}' "$WORKER")"
COMPOSE=(docker compose -p "$PROJECT" --project-directory "$ROOT")
HAS_DEV=0
for f in "${FILES[@]}"; do
  [[ -f $f ]] || fail "Original Compose file not found: $f"
  COMPOSE+=(-f "$f")
  [[ $f != "$ROOT/docker-compose.nyc-v2-dev.yaml" ]] || HAS_DEV=1
done
[[ $HAS_DEV == 1 ]] || fail 'Original Compose chain does not include V2 dev configuration'

# Validate the actual merged chain without printing interpolated credentials.
"${COMPOSE[@]}" --profile "*" config --format json | python -c '
import json, sys
c = json.load(sys.stdin)
v = c["volumes"]["nyc-v2-control"]
assert v["external"] is True and v["name"] == "nyc-v2-control"
for name in ("airflow-worker", "airflow-scheduler", "airflow-dag-processor",
             "airflow-cli", "airflow-apiserver", "airflow-triggerer", "airflow-init", "flower"):
    volumes = c["services"][name]["volumes"]
    m = [x for x in volumes if x["target"] == "/opt/airflow/data/control"]
    assert len(m) == 1 and m[0]["type"] == "volume" and m[0]["source"] == "nyc-v2-control"
    assert m[0]["volume"]["nocopy"] is True and not m[0].get("read_only", False)
print("Merged Compose control mounts verified")
'
if docker volume inspect "$VOLUME" >/dev/null 2>&1; then
  fail 'Control volume already exists; do not overwrite or delete it'
fi

IMAGE=$(docker inspect -f '{{.Image}}' "$WORKER")
IDENTITY=$(docker exec "$WORKER" python -c 'import os; print(f"{os.getuid()}:{os.getgid()}")')
[[ $IDENTITY =~ ^[0-9]+:[0-9]+$ ]] || fail 'Invalid runtime identity'
RUNTIME_UID=${IDENTITY%:*}
RUNTIME_GID=${IDENTITY#*:}
[[ $RUNTIME_UID != 0 ]] || fail 'Expected non-root Airflow identity'
# Check both helper identities before stopping any service.
for identity in 0:0 "$IDENTITY"; do
  docker run --rm --pull never --network none --user "$identity" \
    --mount "type=bind,source=$SCRIPTS,target=/opt/airflow/scripts,readonly" \
    --env PYTHONPATH=/opt/airflow --env PYTHONUSERBASE=/home/airflow/.local \
    --entrypoint python "$IMAGE" -c 'from scripts.migrate_control_volume import inventory, inventory_digest; from scripts.refresh_state_store import RefreshStateStore; print("PASS: migration helper imports")'
done
# Guard against carrying an unexpected runtime or multiple workers through migration.
RUNNING=()
SERVICES=()
IDS_RAW=$(docker ps -q --filter "label=com.docker.compose.project=$PROJECT")
mapfile -t IDS <<< "$IDS_RAW"
for id in "${IDS[@]}"; do
  service=$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.service" }}' "$id")
  case "$service" in
    postgres|redis|streamlit) continue ;;
    airflow-worker|airflow-scheduler|airflow-dag-processor|airflow-apiserver|airflow-triggerer|flower) ;;
    *) fail "Unexpected running service/one-off: $service" ;;
  esac
  [[ $(docker inspect -f '{{.Name}}' "$id") == "/$PROJECT-$service-1" ]] ||
    fail "Unexpected replica or one-off for $service"
  [[ $(docker exec "$id" python -c 'import os; print(f"{os.getuid()}:{os.getgid()}")') == "$IDENTITY" ]] ||
    fail "Different runtime identity for $service"
  image_ref=$(docker inspect -f '{{.Config.Image}}' "$id")
  [[ $(docker image inspect -f '{{.Id}}' "$image_ref") == $(docker inspect -f '{{.Image}}' "$id") ]] ||
    fail "Existing image tag changed for $service; migration must not update images"
  RUNNING+=("$id")
  SERVICES+=("$service")
done
[[ " ${SERVICES[*]} " == *" airflow-worker "* ]] || fail 'No running Airflow worker in project'

idle() {
  docker exec -i "$WORKER" python - <<'PYIDLE'
from airflow.models import DagModel, DagRun, TaskInstance
from airflow.utils.session import create_session
with create_session() as session:
    runs = session.query(DagRun).filter(DagRun.state.in_(["queued", "running"])).count()
    tasks = session.query(TaskInstance).filter(TaskInstance.state.in_(
        ["scheduled", "queued", "running", "up_for_retry", "up_for_reschedule", "deferred", "restarting"]
    )).count()
    if runs or tasks:
        raise SystemExit(f"Active runs={runs}, active tasks={tasks}; wait for quiescence")
    scheduled = session.query(DagModel).filter(
        DagModel.is_active.is_(True),
        DagModel.is_paused.is_(False),
        DagModel.next_dagrun_create_after.isnot(None),
    ).count()
    if scheduled:
        raise SystemExit(f"{scheduled} unpaused scheduled DAG(s); pause during maintenance")
    print("No active DAG runs, tasks or enabled scheduled DAGs")
PYIDLE
}

HOLDER=""
cleanup() {
  rc=$?
  if [[ -n $HOLDER ]]; then docker rm -f "$HOLDER" >/dev/null 2>&1 || true; fi
  if [[ $rc != 0 ]]; then
    printf '\nMigration stopped. Do not re-run, initialize, delete volumes or restart from the old stack blindly.\nInspect source/backup, volume and container status before recovery.\n' >&2
  fi
}
trap cleanup EXIT
idle
printf 'Stopping only original Airflow services: %s\n' "${SERVICES[*]}"
# Freeze new scheduling/submissions first; keep worker available for final DB/state check.
for service in airflow-scheduler airflow-apiserver airflow-dag-processor airflow-triggerer flower; do
  if [[ " ${SERVICES[*]} " == *" $service "* ]]; then
    docker stop -t 60 "$PROJECT-$service-1" >/dev/null
  fi
done
idle
DIGESTS=$(docker exec -i "$WORKER" python - "$REVISION" <<'PYSTATE'
import hashlib, sys
from scripts.refresh_state_store import RefreshStateStore
from scripts.migrate_control_volume import inventory, inventory_digest
store = RefreshStateStore()
state = store.load()
if state.revision != int(sys.argv[1]) or state.pending is not None or state.committed is None:
    raise SystemExit("Committed state/pending candidate does not match migration gate")
print(hashlib.sha256(store.path.read_bytes()).hexdigest(), inventory_digest(inventory(store.directory.parent)))
PYSTATE
)
read -r DIGEST TREE_DIGEST <<< "$DIGESTS"
[[ $DIGEST =~ ^[a-f0-9]{64}$ && $TREE_DIGEST =~ ^[a-f0-9]{64}$ ]] || fail 'Could not verify old worker state'
docker stop -t 120 "$WORKER" >/dev/null
# Only unrelated backing services should remain in this project.
for id in $(docker ps -q --filter "label=com.docker.compose.project=$PROJECT"); do
  service=$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.service" }}' "$id")
  case "$service" in postgres|redis|streamlit) ;; *) fail "Writer still running: $service" ;; esac
done

# New volume is empty, external and intentionally not removed on any error.
docker volume create --driver local "$VOLUME" >/dev/null
COMMON=(docker run --rm --pull never --network none
  --mount "type=volume,source=$VOLUME,target=/control,volume-nocopy"
  --mount "type=bind,source=$SCRIPTS,target=/opt/airflow/scripts,readonly"
  --env PYTHONPATH=/opt/airflow --env PYTHONUSERBASE=/home/airflow/.local --entrypoint python)
"${COMMON[@]}" --user 0:0 \
  --mount "type=bind,source=$SOURCE,target=/old,readonly" \
  "$IMAGE" -m scripts.migrate_control_volume /old /control \
  --revision "$REVISION" --state-digest "$DIGEST" --tree-digest "$TREE_DIGEST" --uid "$RUNTIME_UID" --gid "$RUNTIME_GID"

# Two independent containers must contend on the actual stable refresh lock.
HOLDER=$(docker run -d --pull never --network none --user "$IDENTITY" \
  --mount "type=volume,source=$VOLUME,target=/control,volume-nocopy" \
  --entrypoint python "$IMAGE" -u -c '
import fcntl, time
with open("/control/refresh/.refresh_state.lock", "r+b") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("LOCK_HELD", flush=True)
    time.sleep(120)
')
READY=0
for _ in {1..20}; do
  if docker logs "$HOLDER" 2>&1 | grep -qx LOCK_HELD; then READY=1; break; fi
  sleep 1
done
[[ $READY == 1 ]] || fail 'Lock probe holder did not start'
"${COMMON[@]}" --user "$IDENTITY" "$IMAGE" -c '
from pathlib import Path
from scripts.refresh_state_store import RefreshStateStore, RefreshStateConflict
try:
    RefreshStateStore(Path("/control/refresh")).load()
except RefreshStateConflict:
    print("PASS: cross-container lock exclusion")
else:
    raise SystemExit("FAIL: conflicting lock acquired")
'
[[ $(docker inspect -f '{{.State.Running}}' "$HOLDER") == true ]] || fail 'Lock probe expired prematurely'
docker rm -f "$HOLDER" >/dev/null
HOLDER=""
"${COMMON[@]}" --user "$IDENTITY" "$IMAGE" -c '
import hashlib, sys
from pathlib import Path
from scripts.refresh_state_store import RefreshStateStore
store = RefreshStateStore(Path("/control/refresh"))
state = store.load()
assert state.revision == int(sys.argv[1]) and state.pending is None and state.committed
assert hashlib.sha256(store.path.read_bytes()).hexdigest() == sys.argv[2]
print("PASS: native volume readback and lock released")
' "$REVISION" "$DIGEST"

# Preserve the old directory, under the ignored data tree. The marker is hidden
# by the mounted volume in containers and prevents accidental host re-bootstrap.
mv -T -- "$SOURCE" "$BACKUP"
mkdir -- "$SOURCE"
printf 'Migrated to %s; backup: %s\n' "$VOLUME" "$(basename "$BACKUP")" > "$MARKER"
printf 'Original control directory retained: %s\n' "$BACKUP"

# Recreate ONLY previously running Airflow services; no dependencies, builds,
# pull, serving restart, or database/Redis/Delta lifecycle changes.
"${COMPOSE[@]}" up --no-start --no-deps --force-recreate --no-build --pull never "${SERVICES[@]}"
for service in "${SERVICES[@]}"; do
  container=$PROJECT-$service-1
  mounted=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/opt/airflow/data/control"}}{{.Type}}:{{.Name}}:{{.RW}}{{end}}{{end}}' "$container")
  [[ $mounted == "volume:$VOLUME:true" ]] || fail "Unexpected control mount on $container"
done
# Start the exact previously running services (not stopped dependencies).
docker start "$WORKER" >/dev/null
for service in "${SERVICES[@]}"; do
  [[ $service == airflow-worker || $service == airflow-scheduler ]] ||
    docker start "$PROJECT-$service-1" >/dev/null
done
if [[ " ${SERVICES[*]} " == *" airflow-scheduler "* ]]; then
  docker start "$PROJECT-airflow-scheduler-1" >/dev/null
fi
"${COMPOSE[@]}" ps
printf 'Migration completed; keep backup and volume. Recheck worker/scheduler readback and health before resuming DAGs.\n'
