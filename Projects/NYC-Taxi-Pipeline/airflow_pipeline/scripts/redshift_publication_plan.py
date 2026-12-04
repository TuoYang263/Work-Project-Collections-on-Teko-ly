"""R4.5: generate a reconciliation-bound publication plan."""

import json
import re

from scripts.redshift_load_coordinator import build_operations
from scripts.redshift_reconciliation import BUSINESS_METRICS
from scripts.redshift_execution_journal import NAMESPACE_ARN
from scripts.redshift_sql_executor import WORKGROUP_ARN, fingerprint


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_deployment(deployment):
    workgroup = deployment.get("workgroup_arn")
    namespace = deployment.get("namespace_arn")
    database = deployment.get("database")
    require(
        isinstance(workgroup, str) and WORKGROUP_ARN.fullmatch(workgroup),
        "Invalid workgroup ARN",
    )
    require(
        isinstance(namespace, str) and NAMESPACE_ARN.fullmatch(namespace),
        "Invalid namespace ARN",
    )
    require(
        workgroup.split(":")[4] == namespace.split(":")[4],
        "Deployment account mismatch",
    )
    require(database == "nyc_v2", "Unexpected database")


def validate_reconciliation(plan, report, deployment, approved_plan_sha256):
    require(
        type(report.get("schema_version")) is int and report["schema_version"] == 1,
        "Unsupported reconciliation version",
    )
    require(
        report.get("status") == "RECONCILED"
        and report.get("publication_allowed") is False,
        "Invalid reconciliation status",
    )
    audit_id = report.get("audit_id")
    require(
        isinstance(audit_id, str) and re.fullmatch(r"[0-9a-f]{32}", audit_id),
        "Invalid audit ID",
    )
    expected_identity = {
        "gold_release_id": plan["gold_release_id"],
        "plan_sha256": approved_plan_sha256,
        "manifest_sha256": plan["manifest_sha256"],
        "workgroup_arn": deployment["workgroup_arn"],
        "namespace_arn": deployment["namespace_arn"],
        "database": deployment["database"],
    }
    for key, value in expected_identity.items():
        require(report.get(key) == value, f"Reconciliation identity mismatch: {key}")
    reports = report.get("tables")
    require(
        isinstance(reports, dict)
        and set(reports) == {table["table"] for table in plan["tables"]},
        "Reconciliation table inventory mismatch",
    )
    statement_ids = set()
    for table in plan["tables"]:
        name = table["table"]
        evidence = reports[name]
        require(isinstance(evidence, dict), f"Invalid table evidence: {name}")
        require(evidence.get("status") == "PASS", f"Table not reconciled: {name}")
        require(
            evidence.get("staging_table") == table["staging_table"],
            f"Staging table mismatch: {name}",
        )
        require(evidence.get("schema") == table["columns"], f"Schema mismatch: {name}")
        for side in ("expected", "actual"):
            values = evidence.get(side)
            require(isinstance(values, dict), f"Missing metrics evidence: {name}")
            require(
                type(values.get("row_count")) is int
                and values["row_count"] == table["expected_rows"],
                f"Row count mismatch: {name}",
            )
            metrics = values.get("metrics")
            require(
                isinstance(metrics, dict)
                and set(metrics) == set(BUSINESS_METRICS[name])
                and all(type(value) is int for value in metrics.values()),
                f"Invalid business metrics: {name}",
            )
        require(
            evidence["expected"] == evidence["actual"],
            f"Business metric mismatch: {name}",
        )
        for key in ("schema_statement_id", "metrics_statement_id"):
            statement_id = evidence.get(key)
            require(
                isinstance(statement_id, str)
                and bool(statement_id.strip())
                and statement_id not in statement_ids,
                "Invalid reconciliation statement evidence",
            )
            statement_ids.add(statement_id)


def build_view_sql(table):
    columns = ", ".join(f'"{column["name"]}"' for column in table["columns"])
    name = table["table"]
    staging = table["staging_table"]
    return (
        f'CREATE OR REPLACE VIEW nyc_serving."{name}" AS '
        f"SELECT {columns} "
        f'FROM nyc_stage."{staging}";'
    )


def build_publication_plan(
    plan_bytes,
    manifest_bytes,
    *,
    approved_plan_sha256,
    approved_manifest_sha256,
    bucket,
    release_id,
    reconciliation,
    deployment,
    expected_active=None,
):
    # Reuse the canonical COPY plan validation.
    build_operations(
        plan_bytes,
        manifest_bytes,
        approved_plan_sha256=approved_plan_sha256,
        approved_manifest_sha256=approved_manifest_sha256,
        bucket=bucket,
        release_id=release_id,
    )
    plan = json.loads(plan_bytes)
    validate_deployment(deployment)
    validate_reconciliation(plan, reconciliation, deployment, approved_plan_sha256)
    require(
        expected_active is None
        or (
            isinstance(expected_active, list)
            and len(expected_active) == 7
            and all(isinstance(value, str) and value for value in expected_active)
        ),
        "Invalid expected active release",
    )
    audit_id = reconciliation["audit_id"]
    reconciliation_sha256 = fingerprint(reconciliation)
    activation_id = fingerprint(
        {
            "namespace_arn": deployment["namespace_arn"],
            "previous_active": expected_active,
            "reconciliation_sha256": reconciliation_sha256,
        }
    )
    window = plan["logical_window"]
    sqls = ["CREATE SCHEMA IF NOT EXISTS nyc_serving;"]
    for table in plan["tables"]:
        sqls.append(build_view_sql(table))
    # Fixed column types preserve the metadata view contract.
    sqls.append(
        "CREATE OR REPLACE VIEW "
        "nyc_serving.active_release AS SELECT "
        f"CAST('{release_id}' AS VARCHAR(128)) "
        "AS gold_release_id, "
        f"CAST('{approved_plan_sha256}' AS VARCHAR(64)) "
        "AS plan_sha256, "
        f"CAST('{approved_manifest_sha256}' AS VARCHAR(64)) "
        "AS manifest_sha256, "
        f"CAST('{audit_id}' AS VARCHAR(32)) AS audit_id, "
        f"DATE '{window['start']}' AS window_start, "
        f"DATE '{window['end_exclusive']}' "
        "AS window_end_exclusive, "
        f"CAST('{activation_id}' AS VARCHAR(64)) AS activation_id;"
    )
    return {
        "schema_version": 1,
        "gold_release_id": release_id,
        "audit_id": audit_id,
        "activation_id": activation_id,
        "plan_sha256": approved_plan_sha256,
        "manifest_sha256": approved_manifest_sha256,
        "workgroup_arn": deployment["workgroup_arn"],
        "namespace_arn": deployment["namespace_arn"],
        "database": deployment["database"],
        "logical_window": window,
        "reconciliation_sha256": reconciliation_sha256,
        "sqls": sqls,
        "sql_sha256": fingerprint(sqls),
        "execution_mode": "TRANSACTION",
        "status": "PLANNED",
        "auto_execute": False,
        "publication_allowed": False,
    }
