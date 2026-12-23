"""Export the reviewed runtime configuration from an exact Git commit.

Digest parameters must originate from separately authorized, tested and
published images. This tool performs no registry operation and does not
claim image provenance solely from caller-supplied digest strings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from runtime_guard import check_manifest, DIGEST, REVISION, HOST_FILES

PROJECT = "Projects/NYC-Taxi-Pipeline/"
MODULE = "infra/redshift_serverless/"
PATHS = ("docker-compose.nyc-v2-cloud.yaml", *HOST_FILES, *(
    MODULE + name for name in (
        "backend.tf", "endpoints.tf", "iam.tf", "network.tf", "outputs.tf",
        "providers.tf", "redshift.tf", "security.tf", "variables.tf",
        "versions.tf", ".terraform.lock.hcl"
    )
))


def export(repo, revision, output, images):
    if not REVISION.fullmatch(revision):
        raise ValueError("Exact 40-character committed revision required")
    if len(images) != 3 or any(not DIGEST.fullmatch(image) for image in images):
        raise ValueError("Three immutable image references required")
    repo = Path(repo).resolve(strict=True)
    actual = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
        text=True, timeout=15
    ).strip()
    if actual != revision:
        raise ValueError("Exact commit mismatch")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Release directory already exists")
    # Read only expressly allowlisted paths from git, never local env/state/keys.
    files = {
        name: subprocess.check_output(
            ["git", "-C", str(repo), "show", revision + ":" + PROJECT + name],
            timeout=15
        )
        for name in PATHS
    }
    output.mkdir(mode=0o700, parents=False)
    for name, content in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {
        "schema": 1, "source_revision": revision,
        **dict(zip(("runtime_image", "postgres_image", "redis_image"), images)),
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    }
    check_manifest(manifest, output)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime-image", required=True)
    p.add_argument("--postgres-image", required=True)
    p.add_argument("--redis-image", required=True)
    a = p.parse_args()
    export(a.repo, a.revision, a.output, (a.runtime_image, a.postgres_image, a.redis_image))
    print("CANDIDATE_EXPORTED; image provenance and deployment are separate gates")
