#!/usr/bin/env bash
# Explicitly authorized local encrypted scratch restore only; never production.
set -euo pipefail
umask 077
if [[ $# != 5 || "$5" != "--confirm-isolated-encrypted-scratch" ]]; then
    echo "Usage: $0 BACKUP NEW_SCRATCH MANIFEST_SHA256 POSTGRES13_IMAGE@sha256:DIGEST --confirm-isolated-encrypted-scratch" >&2
    exit 2
fi
backup="$1"; restored="$2"; expected="$3"; image="$4"
[[ "$image" =~ ^[a-zA-Z0-9][a-zA-Z0-9./:_-]*@sha256:[a-f0-9]{64}$ ]] || { echo "STOP: immutable PostgreSQL image required"; exit 1; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${PYTHON:-python3}"
export PYTHONPATH="$here/../airflow_pipeline" PYTHONDONTWRITEBYTECODE=1 AWS_EC2_METADATA_DISABLED=true
# Neither the backup nor scratch may be the live WSL/EC2 runtime. Refuse nested
# destinations and symlinked ancestors before creating anything.
"$py" - "$backup" "$restored" <<'PY'
import sys
from pathlib import Path
from scripts.c4_migration_backup import private_root
source = private_root(sys.argv[1])
target = Path(sys.argv[2]).absolute()
parent = target.parent
if (parent.resolve(strict=True) != parent or target.exists() or target.is_symlink()
        or source == target or source in target.parents or target in source.parents
        or any(root == target or root in target.parents for root in
               (Path("/srv/nyc-runtime-data"), Path("/opt/airflow"), Path("/var/lib/docker")))):
    raise SystemExit("STOP: use a new independent encrypted scratch path")
private_root(parent)
PY
"$py" -m scripts.c4_migration_backup verify "$backup" --manifest-sha256 "$expected"
docker image inspect "$image" >/dev/null # no pull or build
mkdir -m 700 -- "$restored"
mkdir -m 700 -- "$restored/db"
# Verify exact native UID/GID/mode afterwards. No ownership normalization.
cp -a -- "$backup/data" "$backup/logs" "$backup/historical_logs" "$restored/"
cid=""
cleanup() {
    rc=$?
    if [[ -n "$cid" ]]; then
        if ! docker rm -f -v "$cid" >/dev/null 2>&1; then
            echo "STOP: isolated restore container cleanup failed; inspect only this container: $cid" >&2
            rc=1
        fi
    fi
    if (( rc != 0 )); then echo "C4_RESTORE_BLOCKED; preserve private scratch; no launch approval" >&2; fi
    exit "$rc"
}
trap cleanup EXIT
# No network, ports, bind mounts, production env or persistent Docker volume.
# PostgreSQL data lives in bounded tmpfs; do not use on unencrypted swap.
cid="$(docker create --pull never --network none --log-driver none \
    --label nyc.c4.purpose=isolated-migration-restore --memory 1g --cpus 1 --pids-limit 128 \
    --tmpfs /var/lib/postgresql/data:rw,nosuid,nodev,size=512m \
    -e POSTGRES_USER=airflow -e POSTGRES_DB=airflow -e POSTGRES_HOST_AUTH_METHOD=trust "$image")"
[[ "$cid" =~ ^[a-f0-9]{64}$ ]] || { cid=""; echo "STOP: unexpected Docker container ID"; exit 1; }
docker start "$cid" >/dev/null
# Official image first starts a temporary server; TCP only succeeds after final startup.
ready=false
for attempt in $(seq 1 60); do
    if docker exec "$cid" pg_isready -h 127.0.0.1 -U airflow -d airflow >/dev/null 2>&1; then
        ready=true; break
    fi
    sleep 1
done
[[ "$ready" == true ]] || { echo "STOP: isolated PostgreSQL not ready"; exit 1; }
# Custom archive uses stdin. Errors are not echoed (could include private rows).
docker exec -i "$cid" pg_restore --exit-on-error --single-transaction -U airflow -d airflow \
    < "$backup/db/airflow.dump" >/dev/null 2>&1
docker exec "$cid" pg_dump --schema-only --no-password -U airflow -d airflow \
    > "$restored/db/schema.sql" 2>/dev/null
docker exec -i "$cid" psql -X -qAt -v ON_ERROR_STOP=1 -U airflow -d airflow \
    < "$here/migration_db_fingerprint.sql" > "$restored/db/fingerprint.jsonl" 2>/dev/null
"$py" -m scripts.c4_migration_backup verify-restore "$backup" "$restored" --manifest-sha256 "$expected"
# EXIT handler removes only the exact disposable container.
