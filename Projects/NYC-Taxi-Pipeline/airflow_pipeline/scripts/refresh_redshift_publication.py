"""B3 publication from the exact successful automatic Gold run.

No new scheduler, retry, watermark commit, cache activation or destroy.
The B4 runtime must own cleanup before this paid path may be enabled.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from scripts import refresh_authorization as auth
from scripts.gold_release_plan import build_gold_release_spec
from scripts.redshift_bootstrap_plan import build_bootstrap_plan, RUNTIME_USER
from scripts.redshift_cloud_integration import (
    API_CONFIG,
    DEPLOYMENT_ROLE,
    RUNTIME_ROLE,
    verify_deployment,
    verify_identity,
)
from scripts.redshift_cloud_runner import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_RELEASE_BYTES,
    prepare_release,
)
from scripts.redshift_copy_plan import build_copy_plan
from scripts.redshift_execution_journal import DynamoDBExecutionJournal
from scripts.redshift_load_coordinator import ReleaseLoadCoordinator
from scripts.redshift_publication_coordinator import PublicationCoordinator
from scripts.redshift_reconciliation import DataReconciliationGate, fetch_rows
from scripts.redshift_s3_staging import build_inventory, put_verified
from scripts.redshift_sql_executor import RedshiftSQLExecutor
from scripts.refresh_execution import (
    CONF_KEY,
    DAG_ID,
    automatic_receipt,
    load_successful_lineage,
    read_reserved_pending,
    verify_staged_lineage,
)
from scripts.refresh_redshift_infrastructure import (
    ACCOUNT,
    NAMESPACE,
    REGION,
    provision,
    require,
)
from scripts.refresh_runtime import lookup_child
from scripts.run_evidence import (
    DEFAULT_RUN_EVIDENCE_DIR,
    load_durable_run_evidence,
    record_redshift_checkpoint,
    record_redshift_lifecycle,
)
from scripts.serving_cache_contract import validate_certified_release
from scripts.serving_snapshot_integrity import TABLES

ROOT = Path(__file__).resolve().parents[1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _manifest_for_gold(pending, lineage, base_dir):
    binding = pending.execution
    spec = build_gold_release_spec(
        dag_id=binding.dag_id, run_id=binding.run_id, base_dir=str(base_dir)
    )
    path = Path(spec["active_manifest"])
    expected = {
        "schema_version": 1,
        "release_id": lineage["gold_release_id"],
        "table_paths": {
            name: str(Path(spec["candidate_root"]) / name) for name in TABLES
        },
        "table_versions": lineage["gold_delta_versions"],
        "logical_window": lineage["logical_window"],
    }
    require(
        not path.is_symlink()
        and path.is_file()
        and json.loads(path.read_bytes()) == expected,
        "Current Gold manifest differs from actual run lineage",
    )
    return path


def _stage(pending, lineage, runtime, gate, *, bucket, base_dir, directory):
    from scripts.pipeline_runner import _run_before_deadline

    active = _manifest_for_gold(pending, lineage, base_dir)
    release_id = lineage["gold_release_id"]
    output_root = Path(base_dir) / "data/delta/serving_exports"
    release = output_root / release_id
    if not release.exists():
        receipt = gate()
        _run_before_deadline(
            [
                sys.executable,
                "-m",
                "scripts.redshift_serving_export",
                "--manifest",
                str(active),
                "--output-root",
                str(output_root),
            ],
            receipt.expires_at,
        )
    # An incomplete existing export fails seal verification. Never delete or overwrite it.
    _manifest_for_gold(pending, lineage, base_dir)
    inventory = build_inventory(output_root, release_id, bucket)
    manifest = inventory["objects"][-1]
    require(
        manifest.key == inventory["release_manifest_key"] and manifest.body is not None,
        "Missing staged release manifest",
    )
    manifest_bytes = manifest.body
    verify_staged_lineage(pending, manifest_bytes, directory=directory)
    approved_manifest = digest(manifest_bytes)
    plan = build_copy_plan(
        manifest_bytes,
        approved_sha256=approved_manifest,
        bucket=bucket,
        release_id=release_id,
    )
    plan_bytes = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    require(
        inventory["parquet_bytes"] <= DEFAULT_MAX_RELEASE_BYTES
        and all(
            f["size_bytes"] <= DEFAULT_MAX_FILE_BYTES
            for t in plan["tables"]
            for f in t["files"]
        ),
        "Release exceeds existing verified byte limits",
    )
    s3 = runtime.client("s3", config=API_CONFIG)
    gate()
    s3.head_bucket(Bucket=bucket, ExpectedBucketOwner=ACCOUNT)
    for item in inventory["objects"]:
        gate()
        put_verified(s3, bucket, item)
    contract = {
        "bucket": bucket,
        "release_id": release_id,
        "approved_manifest_sha256": approved_manifest,
        "approved_plan_sha256": digest(plan_bytes),
    }
    gate()
    prepared = prepare_release(s3, **contract)
    require(
        prepared["manifest_bytes"] == manifest_bytes
        and prepared["plan_bytes"] == plan_bytes,
        "Remote staging evidence differs from local release",
    )
    return release, contract, prepared


def _bootstrap_query(client, target, gate, sqls, *, secret=None, key):
    """Fixed bootstrap SQL only; no blind retries after ambiguous response."""
    receipt = gate()
    remaining = min(120, receipt.expires_at - time.time())
    require(remaining > 0, "Bootstrap deadline expired")
    deadline = time.monotonic() + remaining
    token = digest(f"{target.workgroup_arn}:{key}".encode())
    parameters = dict(
        WorkgroupName=target.workgroup_arn,
        Database=target.database,
        ClientToken=token,
        StatementName=f"nyc-v2-bootstrap-{token}",
    )
    if secret:
        parameters["SecretArn"] = secret
    response = (
        client.execute_statement(Sql=sqls[0], **parameters)
        if len(sqls) == 1
        else client.batch_execute_statement(Sqls=sqls, **parameters)
    )
    statement_id = response["Id"]
    while time.monotonic() < deadline:
        status = client.describe_statement(Id=statement_id)
        require(status["Id"] == statement_id, "Bootstrap statement identity mismatch")
        if status["Status"] == "FINISHED":
            rows = (
                fetch_rows(client, statement_id) if status.get("HasResultSet") else []
            )
            return statement_id, rows
        require(
            status["Status"] in {"SUBMITTED", "PICKED", "STARTED"},
            "Bootstrap SQL failed or has unknown status",
        )
        time.sleep(2)
    # Cancellation is best effort; a timeout is never proof of quiescence.
    client.cancel_statement(Id=statement_id)
    raise RuntimeError("Bootstrap deadline expired; reconcile actual statement")


def bootstrap(runtime, deploy, target, deployment, gate):
    """Use the namespace's own managed administrator secret, never its value."""
    plan = build_bootstrap_plan(deployment)
    redshift = deploy.client("redshift-serverless", config=API_CONFIG)
    ns = redshift.get_namespace(namespaceName=NAMESPACE)["namespace"]
    secret = ns.get("adminPasswordSecretArn")
    require(
        ns["namespaceArn"] == target.namespace_arn
        and isinstance(secret, str)
        and secret.startswith(f"arn:aws:secretsmanager:{REGION}:{ACCOUNT}:secret:")
        and isinstance(ns.get("adminUsername"), str),
        "Managed namespace administrator identity missing",
    )
    runtime_data = runtime.client("redshift-data", config=API_CONFIG)
    admin_data = deploy.client("redshift-data", config=API_CONFIG)
    user_id, rows = _bootstrap_query(
        runtime_data, target, gate, [plan["identity_sql"]], key="runtime"
    )
    require(
        rows == [[RUNTIME_USER, target.database]], "Wrong runtime database identity"
    )
    admin_id, rows = _bootstrap_query(
        admin_data, target, gate, [plan["identity_sql"]], secret=secret, key="admin"
    )
    require(
        rows == [[ns["adminUsername"], target.database]],
        "Wrong namespace admin identity",
    )
    grant_id, _ = _bootstrap_query(
        admin_data, target, gate, plan["grant_sqls"], secret=secret, key="grant"
    )
    # The existing reconciliation decoder handles integer/string fields only.
    # Convert the generated boolean verification expression to an integer.
    expression = plan["verification_sql"].removeprefix("SELECT ").removesuffix(";")
    verify_sql = f"SELECT CASE WHEN ({expression}) THEN 1 ELSE 0 END;"
    verify_id, rows = _bootstrap_query(
        runtime_data, target, gate, [verify_sql], key="verify"
    )
    require(rows == [[1]], "Runtime COPY privilege not verified")
    return {
        "runtime_statement_id": user_id,
        "admin_statement_id": admin_id,
        "grant_statement_id": grant_id,
        "verification_statement_id": verify_id,
    }


class AuthorizedExecutor(RedshiftSQLExecutor):
    """Every new SQL statement consumes the same original admission deadline."""

    def __init__(self, *args, gate, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = gate

    def execute(self, *args, **kwargs):
        receipt = self.gate()
        remaining = receipt.expires_at - time.time()
        require(remaining > 0, "Redshift authorization deadline expired")
        self.timeout_seconds = min(120, remaining)
        return super().execute(*args, **kwargs)


def _publish(runtime, deploy, target, deployment, contract, prepared, gate, checkpoint):
    verify_identity(runtime, RUNTIME_ROLE, target)
    verify_identity(deploy, DEPLOYMENT_ROLE, target)
    gate()
    verified = verify_deployment(
        deploy.client("redshift-serverless", config=API_CONFIG),
        runtime.client("dynamodb", config=API_CONFIG),
        target=target,
    )
    require(verified == deployment, "Deployment changed before loading")
    table = runtime.resource("dynamodb", config=API_CONFIG).Table(
        target.journal_table_name
    )
    journal = DynamoDBExecutionJournal(table, namespace_arn=target.namespace_arn)
    executor = AuthorizedExecutor(
        runtime.client("redshift-data", config=API_CONFIG),
        journal,
        workgroup_arn=target.workgroup_arn,
        database=target.database,
        gate=gate,
    )
    arguments = (prepared["plan_bytes"], prepared["manifest_bytes"])
    load = ReleaseLoadCoordinator(executor).run_release(
        *arguments, **contract, approved=True
    )
    require(load["status"] == "LOADED_PENDING_RECONCILIATION", "Load did not complete")
    reconciliation = DataReconciliationGate(executor).run(
        *arguments, **contract, read_bytes=prepared["read_bytes"], approved=True
    )
    require(reconciliation["status"] == "RECONCILED", "Reconciliation failed")
    checkpoint("RECONCILED", {"load": load, "reconciliation": reconciliation})
    # This warehouse has just been created and verified. Only an empty predecessor
    # is acceptable; never use the VPS active cache as Redshift predecessor.
    publication = PublicationCoordinator(executor).run(
        *arguments,
        **contract,
        reconciliation=reconciliation,
        deployment=deployment,
        read_bytes=prepared["read_bytes"],
        expected_active=None,
        approved=True,
    )
    return reconciliation, publication


def run_publication(
    store,
    result,
    *,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
    base_dir=ROOT,
    lookup=lookup_child,
    cleanup_ready=False,
):
    """One bounded attempt, or read-only certified replay. No-change makes zero AWS calls."""
    if result["action"] == "SKIP":
        return {"action": "SKIP"}
    require(result["action"] == "MONITOR", "Unexpected publication request")
    candidate_id, run_id = result["candidate_id"], result["run_id"]
    pending = read_reserved_pending(
        store, dag_id=DAG_ID, run_id=run_id, conf={CONF_KEY: candidate_id}
    )
    state = store.load()
    receipt = automatic_receipt(state, pending)
    require(
        state.pending == pending and receipt is not None,
        "Missing publication execution owner",
    )
    child = lookup(run_id)
    require(
        child is not None
        and child.dag_id == DAG_ID
        and child.run_id == run_id
        and child.conf == {CONF_KEY: candidate_id}
        and child.state == "success",
        "Actual child does not have successful terminal state",
    )
    lineage = load_successful_lineage(pending, directory=directory)
    record = load_durable_run_evidence(run_id, dag_id=DAG_ID, directory=directory)
    checkpoints = record.get("redshift_checkpoints", {})
    if checkpoints:
        from scripts.run_evidence import REDSHIFT_PHASES

        require(
            type(checkpoints) is dict and set(checkpoints) == set(REDSHIFT_PHASES),
            "Interrupted B3 attempt; reconcile existing resources and evidence",
        )
        certified = checkpoints["CERTIFIED"]
        release = (
            Path(base_dir) / "data/delta/serving_exports" / lineage["gold_release_id"]
        )
        manifest_bytes = certified["manifest_json"].encode()
        verify_staged_lineage(pending, manifest_bytes, directory=directory)
        validate_certified_release(
            release,
            manifest_bytes,
            certified["publication"],
            certified["reconciliation"],
        )
        require(store.load() == state, "Publication ownership changed")
        return {"action": "CERTIFIED", "candidate_id": candidate_id, "run_id": run_id}

    # B3 is staged but NOT admitted to the scheduler until B4 installs the
    # cleanup callback. Direct invocation remains disabled without explicit
    # policy + operator configuration; no environment default enables it.
    require(cleanup_ready is True, "B4 cleanup orchestration is not wired")
    require(
        os.getenv("NYC_V2_REDSHIFT_RUNTIME_ENABLED") == "true", "B3 runtime not enabled"
    )
    path, raw_bucket, bucket = auth.runtime_scope()
    policy = auth.load_authorization_policy(path)
    require(
        policy.account_id == ACCOUNT and policy.role_name == RUNTIME_ROLE,
        "Existing Redshift deployment account/runtime role required",
    )
    module_path = os.environ.get("NYC_V2_REDSHIFT_MODULE_PATH")
    require(module_path, "Trusted Terraform module mount required")
    runtime = auth.runtime_aws_session()

    def gate():
        current = auth.require_runtime_authorization(
            store, candidate_id=candidate_id, run_id=run_id, aws_session=runtime
        )
        require(
            current == receipt and store.load() == state,
            "Publication authorization or owner changed",
        )
        return current

    def checkpoint(phase, evidence):
        if phase == "PARTIAL_INVENTORY":
            record_redshift_lifecycle(
                run_id, DAG_ID, "partial_inventory", evidence, directory=directory
            )
        else:
            record_redshift_checkpoint(
                run_id, DAG_ID, phase, evidence, directory=directory
            )

    gate()
    # Claim before any S3 upload, Spark export, or provision. A duplicate
    # cannot launch even if the previous worker died without a callback.
    checkpoint(
        "STARTED",
        {
            "candidate_id": candidate_id,
            "release_id": lineage["gold_release_id"],
            "policy_sha256": policy.digest,
        },
    )
    release, contract, prepared = _stage(
        pending,
        lineage,
        runtime,
        gate,
        bucket=bucket,
        base_dir=base_dir,
        directory=directory,
    )
    checkpoint("STAGED", contract)
    import boto3

    deploy = boto3.Session(profile_name="nyc-v2-deploy", region_name=REGION)
    target, deployment = provision(
        runtime=runtime,
        deploy=deploy,
        gate=gate,
        bucket=bucket,
        release_id=contract["release_id"],
        checkpoint=checkpoint,
        module_path=module_path,
    )
    checkpoint("BOOTSTRAPPED", bootstrap(runtime, deploy, target, deployment, gate))
    reconciliation, publication = _publish(
        runtime, deploy, target, deployment, contract, prepared, gate, checkpoint
    )
    validate_certified_release(
        release, prepared["manifest_bytes"], publication, reconciliation
    )
    # Persist completed facts even if the deadline expires after the last SQL.
    checkpoint(
        "CERTIFIED",
        {
            "manifest_json": prepared["manifest_bytes"].decode(),
            "publication": publication,
            "reconciliation": reconciliation,
        },
    )
    require(store.load() == state, "Publication ownership changed")
    return {"action": "CERTIFIED", "candidate_id": candidate_id, "run_id": run_id}
