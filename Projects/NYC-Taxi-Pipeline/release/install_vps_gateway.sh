#!/usr/bin/env bash
# First-time bootstrap only. Run explicitly as existing VPS administrator.
set -euo pipefail
umask 077
[[ "$(id -u)" == 0 ]] || { echo "Run as VPS administrator"; exit 1; }
[[ $# == 1 ]] || { echo "Usage: bash install_vps_gateway.sh STAGED_DIRECTORY"; exit 1; }
stage="$(realpath "$1")"
live=/home/tuo/nyc-v2/app/docker-compose.serving.yaml
live_env=/home/tuo/nyc-v2/config/serving.env
lib=/usr/local/libexec/nyc-v2-serving-release
config=/etc/nyc-v2-serving-release
state=/var/lib/nyc-v2-serving-release
rule=/etc/sudoers.d/nyc-v2-serving-release
for path in "$lib" "$config" "$state" "$rule"; do
  [[ ! -e "$path" && ! -L "$path" ]] || { echo "Existing gateway path: $path; do not overwrite"; exit 1; }
done
for name in deploy_serving.py vps_gateway.py docker-compose.serving.yaml; do
  [[ -f "$stage/$name" && ! -L "$stage/$name" ]] || { echo "Missing staged $name"; exit 1; }
done
[[ -f "$live_env" && ! -L "$live_env" ]]
# Compare semantic bytes only after normalizing CRLF. A substantive drift blocks bootstrap.
python3 - "$stage/docker-compose.serving.yaml" "$live" <<'PYINSTALL'
import pathlib, sys
a, b = [pathlib.Path(p).read_bytes().replace(b"\r\n", b"\n") for p in sys.argv[1:]]
if a != b:
    raise SystemExit("Existing VPS Compose differs from approved source")
print("Normalized Compose identity: PASS")
PYINSTALL
read -r -p "Public dashboard HTTPS URL (empty to use local checks only): " public_url
[[ -z "$public_url" || "$public_url" =~ ^https://[A-Za-z0-9.:-]+/?$ ]] || { echo "Invalid HTTPS origin"; exit 1; }
# Root owns all executable code, Compose/config and deployment state. Do not
# grant Docker-group membership or generic passwordless sudo.
install -d -o root -g root -m 0755 "$lib"
install -d -o root -g root -m 0700 "$config" "$state"
install -o root -g root -m 0644 "$stage/deploy_serving.py" "$lib/deploy_serving.py"
install -o root -g root -m 0755 "$stage/vps_gateway.py" "$lib/vps_gateway.py"
# Linux shebang must use LF even if the WSL working tree uses CRLF.
sed -i 's/\r$//' "$lib/vps_gateway.py" "$lib/deploy_serving.py"
install -o root -g root -m 0600 "$stage/docker-compose.serving.yaml" "$config/docker-compose.serving.yaml"
install -o root -g root -m 0600 "$live_env" "$config/serving.env"
printf '%s\n' "$public_url" > "$config/public_url"
# Compose has build contexts in the approved file; they remain unused with --no-build.
install -d -o root -g root -m 0700 "$config/airflow_pipeline" "$config/streamlit_app/v2"
env -i HOME=/root PATH=/usr/sbin:/usr/bin:/sbin:/bin DOCKER_HOST=unix:///var/run/docker.sock \
  docker compose -p nyc-v2-serving --project-directory "$config" --env-file "$config/serving.env" \
  -f "$config/docker-compose.serving.yaml" config --quiet
visudo -c
tmp="$(mktemp /etc/sudoers.d/.nyc-v2-serving-release.XXXXXX)"
trap 'rm -f -- "$tmp"' EXIT
printf 'tuo ALL=(root) NOPASSWD: /usr/local/libexec/nyc-v2-serving-release/vps_gateway.py ""\n' > "$tmp"
chmod 0440 "$tmp"
visudo -cf "$tmp"
install -o root -g root -m 0440 "$tmp" "$rule"
if ! visudo -c; then
  rm -f -- "$rule"
  exit 1
fi
echo "Installed fixed VPS gateway; no containers recreated and no data refresh requested."
