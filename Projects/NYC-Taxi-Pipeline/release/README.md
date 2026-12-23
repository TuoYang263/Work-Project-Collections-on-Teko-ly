# NYC V2 — C2.2 controlled serving release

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

On the VPS, obtain the **actual** existing project directory and Compose
project name from the live containers. Do not dump container environments:

```bash
docker ps --filter label=com.docker.compose.project=nyc-v2-serving
docker inspect --format '{{index .Config.Labels "com.docker.compose.project.working_dir"}}' nyc-v2-serving-api-1
docker inspect --format '{{index .Config.Labels "com.docker.compose.project.config_files"}}' nyc-v2-serving-api-1
```

Use the actual existing serving environment file and the exact existing
`docker-compose.serving.yaml`. The SSH account must already have the narrow
operational access needed to run Docker, read the certified cache pointer and
create its own release state directory. No root login or extra permissions are
requested by the application. The existing Compose must resolve successfully:

```bash
docker compose -p nyc-v2-serving --env-file /ACTUAL/serving.env \
  -f /ACTUAL/docker-compose.serving.yaml config --quiet
```

Create a local-only file in WSL `~/.config/nyc-v2/release.json` (mode 0600)
with the real paths; placeholders below are not commands to execute blindly:

```json
{
  "ssh_host": "YOUR_EXISTING_VPS_ALIAS",
  "project_name": "nyc-v2-serving",
  "project_dir": "/ACTUAL/VPS/PROJECT",
  "env_file": "/ACTUAL/VPS/serving.env",
  "state_dir": "/ACTUAL/VPS/OPERATOR-HOME/.local/share/nyc-v2-serving-release",
  "public_url": "https://YOUR_ACTUAL_DOMAIN"
}
```

The optional public HTTPS origin checks the externally accessible frontend in
addition to the mandatory local UI and API checks; remove that field if not
configured yet. The state directory must be on persistent native Linux storage
outside the certified cache and Airflow control state, owned by the operator.

The fixed GHCR images are `ghcr.io/tuoyang263/nyc-v2-serving-api` and
`ghcr.io/tuoyang263/nyc-v2-serving-frontend`. First publishing uses the
workflow's built-in token. Packages may be private even for a public repository.
For private packages, the VPS operator must independently configure read-only
registry authentication (a token with only `read:packages` and the required
package access, stored on the VPS, never in the repo). For approved public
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
captures their immutable manifest digests and Docker image IDs, creates a
pending deployment, and exports a manifest bound to this run and commit.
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
