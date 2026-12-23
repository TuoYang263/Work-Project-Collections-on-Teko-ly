# NYC V2 — C2.2–C2.4 controlled serving release

## Boundary

Normal commit/push remains CI-only. No routine push publishes images, accesses
the VPS, starts Airflow, writes the certified cache, or calls AWS/Terraform.
After green CI, the operator can explicitly authorize a serving application
release. This is intentionally a controlled CD path, not automatic production
deployment of every commit. Airflow's existing scheduler, refresh authorization,
watermark, delivery ownership and infrastructure lifecycle are independent.

The public GitHub repository does not need VPS SSH credentials, AWS credentials,
a self-hosted runner, or a new inbound SSH endpoint. GitHub-hosted Actions build,
test and publish the exact tested API/frontend images using its scoped
`GITHUB_TOKEN`. The WSL operator reuses the already authorized, host-key-verified
SSH route to the VPS. Actions receives the actual deployment result through a
GitHub deployment record and displays success, failure/rollback or uncertainty.
The operator terminal must remain open until the result has been reported.

## One-time preparation (after ordinary CI is green)

On WSL, verify the existing GitHub CLI login and existing SSH alias:

```bash
gh auth status
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes YOUR_EXISTING_VPS_ALIAS true
```

If GitHub CLI is not authenticated, use its normal interactive authentication.
The operator identity needs permission to push the release tag, read Actions
artifacts and create deployment statuses for this repository. Do not copy SSH
private keys, tokens, AWS config or the release config into this repository.
Do not disable SSH host-key verification.

### VPS deployment privilege boundary

The verified host uses SSH alias `nyc-v2`, account `tuo`, project
`nyc-v2-serving`, Compose `/home/tuo/nyc-v2/app/docker-compose.serving.yaml`
and environment `/home/tuo/nyc-v2/config/serving.env`. The SSH user cannot
access the Docker socket and normal sudo requires a password. Do not add
the user to the Docker group or authorize passwordless Python/Docker/shell.
The fixed gateway is installed once by the existing VPS administrator. It
receives only bounded JSON (status, deploy, recover), uses root-owned
configuration and state, and checks its code fingerprint against the CLI.
It does not accept paths, commands or executable code from SSH. The owner is
trusted to authorize application images; this is a narrow operational entry
point, not a sandbox for hostile container images.

First, from the committed NYC project in WSL, with ordinary CI green, unlock
the existing SSH identity for the operator session if needed:

```bash
eval "$(ssh-agent -s)"
ssh-add -t 7200 ~/.ssh/nyc_v2_hetzner
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nyc-v2 true
```

Transfer only the reviewed committed deployment code and Compose file, no
environment file or credential. A unique private staging directory is
created by the SSH user. Use the existing sudo password only for explicit
one-time installation, not for individual releases:

```bash
(
  set -e
  STAGE="$(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nyc-v2 \
    'mktemp -d "$HOME/nyc-v2-cd-bootstrap.XXXXXX"')"
  [[ "$STAGE" =~ ^/home/tuo/nyc-v2-cd-bootstrap\.[A-Za-z0-9]+$ ]]
  scp -o BatchMode=yes -o StrictHostKeyChecking=yes \
    release/deploy_serving.py release/vps_gateway.py \
    release/install_vps_gateway.sh docker-compose.serving.yaml \
    "nyc-v2:$STAGE/"
  ssh -t -o StrictHostKeyChecking=yes nyc-v2 \
    "sudo bash '$STAGE/install_vps_gateway.sh' '$STAGE'"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nyc-v2 \
    "rm -- '$STAGE/deploy_serving.py' '$STAGE/vps_gateway.py' '$STAGE/install_vps_gateway.sh' '$STAGE/docker-compose.serving.yaml' && rmdir -- '$STAGE'"
)
```

Review the files before running the installer. It checks normalized CRLF/LF
Compose identity, copies the existing host environment into root-only
`/etc/nyc-v2-serving-release/serving.env` without printing it, verifies
Compose configuration without starting containers, and installs the exact
no-argument gateway sudo rule. The optional HTTPS origin is provided during
bootstrap (empty permits only local smoke; verify the public dashboard
separately). The root-owned serving Compose copy uses the same project name
and absolute data mounts; it intentionally does not build from the old
user-owned application directory. Gateway state is separate at
`/var/lib/nyc-v2-serving-release`. Existing cache and containers are untouched
by bootstrap. Subsequent host configuration or gateway upgrades require
explicit administrator review; do not overwrite a pending deployment journal.
The existing data scheduler and refresh controller retain their own paths.

Create the local-only WSL config (no secrets):

```bash
mkdir -p ~/.config/nyc-v2
(umask 077; printf '%s\n' '{"ssh_host":"nyc-v2"}' > ~/.config/nyc-v2/release.json)
python3 release/release_cli.py status
```

The status command requires a green pushed commit and verifies the installed
gateway, normalized Compose identity, live image IDs and existing runtime
contract without creating a release tag, registry publish or deployment.
The one-time install does not authorize future host configuration changes.
If the gateway code changes, the CLI fails closed until an administrator
reviews and upgrades the root-owned scripts. If the root-owned serving env
or Compose configuration must change, reconcile it separately with the live
services before attempting CD.

### C2.4 upgrade of an existing C2.3 gateway

The first real release exposed the difference between classic Docker image IDs
(config digests) and Docker 29's containerd image-store IDs (manifest digests).
The candidate pull stopped before any container replacement or journal write.
Do not rerun the old schema-1 release tag. The new schema-2 manifest verifies
the tested archive's image-config digest against the immutable GHCR manifest,
and the VPS records its own verified local image ID. Only Linux/amd64
single-platform manifests are supported; unrecognized identities fail closed.

After applying and committing C2.4 and passing local tests, use the existing
admin SSH access. Do not run any other release concurrently. Transfer only
the reviewed committed scripts; the administrator explicitly upgrades the
engine under its existing deployment lock, checks the exact C2.3 baseline,
rejects pending recovery and saves a root-owned backup. No restart, Docker
store migration, credential change or bootstrap reinstall is required.

```bash
(
  set -e
  STAGE="$(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nyc-v2 \
    'mktemp -d "$HOME/nyc-v2-cd-upgrade.XXXXXX"')"
  [[ "$STAGE" =~ ^/home/tuo/nyc-v2-cd-upgrade\.[A-Za-z0-9]+$ ]]
  scp -o BatchMode=yes -o StrictHostKeyChecking=yes \
    release/deploy_serving.py release/vps_gateway.py \
    release/upgrade_vps_gateway.py "nyc-v2:$STAGE/"
  ssh -t -o StrictHostKeyChecking=yes nyc-v2 \
    "sudo python3 -I '$STAGE/upgrade_vps_gateway.py' '$STAGE'"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nyc-v2 \
    "rm -- '$STAGE/deploy_serving.py' '$STAGE/vps_gateway.py' '$STAGE/upgrade_vps_gateway.py' && rmdir -- '$STAGE'"
)
```

Once ordinary CI is green, run `python3 release/release_cli.py status` to
verify the new gateway and unchanged live state. Then authorize a fresh
rollback exercise; a verified rollback is intentionally reported as failure
by Actions. Only after that succeeds as an exercise should a normal release
be attempted.

The fixed GHCR images are `ghcr.io/tuoyang263/nyc-v2-serving-api` and
`ghcr.io/tuoyang263/nyc-v2-serving-frontend`. First publishing uses the
workflow's built-in token. Packages may be private even for a public repository.
For private packages, the VPS operator must independently configure read-only
registry authentication (a token with only `read:packages` and the required
package access, stored in the root gateway Docker credential configuration,
never in the repo). For approved public
packages an anonymous pull is sufficient. Review image contents and package
visibility before making packages public. This procedure does not change
package visibility or create tokens automatically.

## Normal release

From the NYC project directory in WSL:

```bash
# Develop, stage only intended files, commit and push normally.
# Wait for the exact branch commit's NYC V2 CI to pass.
python3 release/release_cli.py release
```

The CLI verifies the pushed HEAD and the latest push CI for that exact SHA,
reads the current VPS deployment state over strict SSH, and determines whether
API/frontend production build inputs changed (including shared API contract
files for the frontend). First release updates both; subsequent releases
only restart the affected images. Documentation/tests/airflow-only changes
do not force a serving release. A changed Compose configuration is deliberately
blocked rather than silently applying a new production host contract.

If nothing changed there is nothing to authorize. Otherwise a single
`Deploy this verified release? [y/N]` is presented. Entering no/empty leaves
the deployment unchanged and does not create a release tag. Yes creates a
unique owner-authorized tag containing the commit prefix. A tag-based push
workflow is used so the feature branch can be tested before a merge to the
default branch; the owner and exact prior successful branch CI are checked
again. No additional confirmation is required.

Actions reruns its full CI and exports the *production* serving images that
were tested in that run, rather than rebuilding after CI. The publish job
only runs when all three CI jobs have passed. It pushes versioned candidates,
captures their immutable manifest digests and loaded CI image IDs, verifies
the registry manifest's config digest against the exact tested Docker-save
archive using Buildx, and exports a schema-2 manifest bound to this run and
commit after creating a pending deployment. The local daemon ID may differ
between CI and the VPS. The VPS checks the digest reference, revision, platform
and permitted config/manifest identity, then records the local ID for exact
container health checks and rollback.
Both candidate images are published; only changed images are pulled and
recreated on the VPS. The CLI verifies the manifest, then deploys over SSH.
The Actions "VPS deployment and verified rollback result" job waits up to 30
minutes for the reported real result. A successful CI alone is not evidence
of successful deployment.

The VPS script validates live Compose, read-only mounts, network exposure and
deployed-image identity before making changes. It obtains a local exclusive
lock, records the previous image IDs, retains rollback image tags, persists
a pending journal, then updates only selected services with immutable image
digests (no builds, no dependency restarts). It verifies container health,
API readiness, certified release and activation identity, operations cache
integrity, and frontend HTTP. Independent cache activation is not rolled back.
On failure it restores the prior image IDs and repeats smoke verification.
A failed candidate is still a failed release even when rollback succeeds.
A failed rollback retains the journal and blocks further releases.

## Acceptance and recovery

Once registry access and the VPS contract have been verified, run an explicitly
authorized rollback exercise before the first normal production release:

```bash
python3 release/release_cli.py release --exercise-rollback
```

The exercise performs the actual candidate deployment, waits for candidate
smoke, then intentionally fails and verifies the previous images and smoke.
The CLI and Actions deployment job should report failure with verified
rollback; this is intentional, not a successful release. Do not exercise
against a release with no changed services. Then repeat normal release and
verify the Actions deployment record, public dashboard replay and current
certified data identity. Neither exercise nor normal release requests an ETL.

In the event of a lost SSH response, interrupted release, or unsuccessful
rollback, do not blindly retry. Inspect the VPS and deployment journal first.
An explicit recovery invocation restores the original images using the original
authorized commit and existing Compose; it does not create another candidate:

```bash
python3 release/release_cli.py recover --commit ORIGINAL_AUTHORIZED_FULL_SHA
```

If registry permissions, GitHub status update or network connectivity fail,
reconcile the Actions report against VPS container/image IDs and the local
journal. A GitHub timeout is not proof the old or the new version is live.
Keep the currently deployed image and rollback image tags; do not prune them
during release. Avoid manual base-file-only Compose recreates after CD: the
base image names are local development tags and bypass the recorded deployment
state. Restarting existing containers does not replace their recorded image.
A manual deployment that changes image/configuration is drift and must be
reconciled before the next CD attempt.

Offline local contract tests:

```bash
python3 -m unittest discover -s release -p 'test_*.py'
```

Real registry publishing, VPS deployment, rollback, and browser behavior are
separate integration acceptance checkpoints. This package does not deploy the
Airflow runtime to a different host, toggle a DAG, provision any AWS resources,
change certificate/DDNS configuration or declare V2.0 formally released.
