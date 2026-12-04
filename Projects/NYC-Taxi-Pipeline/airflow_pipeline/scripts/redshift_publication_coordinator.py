"""R4.5B/C: controlled serving activation and recovery."""

import json
import re

from uuid import uuid4

from scripts.redshift_load_coordinator import build_operations

from scripts.redshift_publication_plan import (
    build_publication_plan,
)

from scripts.redshift_reconciliation import (
    build_schema_sql,
    build_metrics_sql,
    collect_source_metrics,
    fetch_rows,
    validate_schema,
    validate_metrics,
)

from scripts.redshift_sql_executor import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    ExecutionStopped,
    fingerprint,
)

from scripts.serving_snapshot_integrity import TABLES


class PublicationFailed(ExecutionStopped):
    """Publication cannot safely proceed."""


def require(condition, message):

    if not condition:
        raise PublicationFailed(message)


def active_identity(plan):

    window = plan["logical_window"]

    return [
        plan["gold_release_id"],
        plan["plan_sha256"],
        plan["manifest_sha256"],
        plan["audit_id"],
        window["start"],
        window["end_exclusive"],
    ]


def validate_view_definition(table, definition):
    """Accept only a simple projection of the expected table."""

    require(
        isinstance(definition, str),
        "Invalid view definition",
    )

    normalized = re.sub(
        r'"([a-z_][a-z0-9_]*)"',
        r"\1",
        definition.strip(),
    )

    normalized = (
        re.sub(
            r"\s+",
            " ",
            normalized,
        )
        .rstrip(";")
        .strip()
    )

    staging = table["staging_table"]

    match = re.fullmatch(
        rf"SELECT (.+?) FROM nyc_stage\.{re.escape(staging)}",
        normalized,
        flags=re.IGNORECASE,
    )

    require(
        match is not None,
        f'View target mismatch: {table["table"]}',
    )

    columns = [column.strip() for column in match.group(1).split(",")]

    expected = [column["name"] for column in table["columns"]]

    require(
        len(columns) == len(expected),
        "View column count mismatch",
    )

    for actual, name in zip(columns, expected):

        require(
            actual
            in {
                name,
                f"{staging}.{name}",
                f"nyc_stage.{staging}.{name}",
            },
            f"View projection mismatch: {name}",
        )


class PublicationCoordinator:
    """Requires an exclusive operator and immutable stage tables."""

    def __init__(self, executor):

        self.executor = executor
        self.journal = executor.journal

    def _record(self, key, sqls):

        operation_id = self.executor.operation_id(key)

        record = self.journal.get(operation_id)

        if record is None:

            return None

        require(
            record["operation_key"] == key
            and record["sql_sha256"] == fingerprint(sqls),
            "Publication journal identity mismatch",
        )

        return record

    def _require_finished(
        self,
        key,
        sqls,
        statement_id=None,
    ):

        record = self._record(key, sqls)

        require(
            record is not None
            and record["state"] == "FINISHED"
            and bool(record["statement_id"]),
            "Missing completed execution evidence",
        )

        if statement_id is not None:

            require(
                record["statement_id"] == statement_id,
                "Statement evidence mismatch",
            )

        return record

    def _verify_evidence(
        self,
        operations,
        copy_plan,
        reconciliation,
        read_bytes,
    ):

        # Verify the original load journal.

        for key, sqls in operations:

            self._require_finished(key, sqls)

        release_id = copy_plan["gold_release_id"]
        audit_id = reconciliation["audit_id"]

        for table in copy_plan["tables"]:

            name = table["table"]

            evidence = reconciliation["tables"][name]

            prefix = f"{release_id}:reconcile:" f"{audit_id}:{name}"

            schema_id = evidence["schema_statement_id"]
            metrics_id = evidence["metrics_statement_id"]

            # Bind every reconciliation statement to the journal.

            self._require_finished(
                f"{prefix}:schema",
                [build_schema_sql(table)],
                schema_id,
            )

            self._require_finished(
                f"{prefix}:metrics",
                [build_metrics_sql(table)],
                metrics_id,
            )

            # Reconstruct the expected metrics from sealed Parquet.

            expected = collect_source_metrics(
                table,
                read_bytes,
            )

            require(
                expected == evidence["expected"],
                f"Source evidence mismatch: {name}",
            )

            schema_rows = fetch_rows(
                self.executor.client,
                schema_id,
            )

            schema = validate_schema(
                table,
                schema_rows,
            )

            require(
                schema == evidence["schema"],
                f"Schema evidence mismatch: {name}",
            )

            metric_rows = fetch_rows(
                self.executor.client,
                metrics_id,
            )

            actual = validate_metrics(
                table,
                expected,
                metric_rows,
            )

            require(
                actual == evidence["actual"],
                f"Metric evidence mismatch: {name}",
            )

    def _query(self, sql):

        key = f"publication:verify:{uuid4().hex}"

        result = self.executor.execute(
            key,
            [sql],
            approved=True,
        )

        require(
            result["status"] == "FINISHED" and result["has_result_set"] is True,
            "Publication verification query failed",
        )

        statement_id = result["statement_id"]

        return fetch_rows(
            self.executor.client,
            statement_id,
        )

    def _read_active(self):

        rows = self._query(
            "SELECT table_name, table_type "
            "FROM svv_tables "
            "WHERE table_catalog = current_database() "
            "AND table_schema = 'nyc_serving' "
            "ORDER BY table_name;"
        )

        if rows == []:

            return None

        expected_names = {
            *TABLES,
            "active_release",
        }

        require(
            all(len(row) == 2 and row[1] == "VIEW" for row in rows)
            and len(rows) == len(expected_names)
            and {row[0] for row in rows} == expected_names,
            "Invalid serving view inventory",
        )

        rows = self._query(
            "SELECT gold_release_id, "
            "plan_sha256, manifest_sha256, audit_id, "
            "CAST(window_start AS VARCHAR(10)), "
            "CAST(window_end_exclusive AS VARCHAR(10)) "
            "FROM nyc_serving.active_release;"
        )

        require(
            len(rows) == 1
            and len(rows[0]) == 6
            and all(isinstance(value, str) and value for value in rows[0]),
            "Invalid active release metadata",
        )

        return rows[0]

    def _verify_activation(self, plan, copy_plan):

        current = self._read_active()

        require(
            current == active_identity(plan),
            "Active release verification mismatch",
        )

        for table in copy_plan["tables"]:

            name = table["table"]

            rows = self._query(f'SHOW VIEW nyc_serving."{name}";')

            require(
                len(rows) == 1 and len(rows[0]) == 1,
                f"Invalid view evidence: {name}",
            )

            validate_view_definition(
                table,
                rows[0][0],
            )

        return current

    def _recover(self, record):

        state = record["state"]

        require(
            state in ACTIVE_STATES | {"UNKNOWN"},
            "Publication requires manual review",
        )

        statement_id = record["statement_id"]

        require(
            bool(statement_id),
            "Missing publication statement ID",
        )

        revision = int(record["revision"])

        try:

            response = self.executor.client.describe_statement(
                Id=statement_id,
            )

            require(
                response.get("Id") == statement_id,
                "Publication statement ID mismatch",
            )

            status = response.get("Status")

            require(
                status in ACTIVE_STATES | TERMINAL_STATES,
                "Invalid publication statement status",
            )

        except Exception as exc:

            raise PublicationFailed("Publication recovery inspection failed") from exc

        self.journal.update(
            record["operation_id"],
            status,
            detail="PUBLICATION_RECOVERY_INSPECTION",
            expected_revision=revision,
        )

        require(
            status == "FINISHED",
            f"Publication recovery incomplete: {status}",
        )

        return statement_id

    def run(
        self,
        plan_bytes,
        manifest_bytes,
        *,
        approved_plan_sha256,
        approved_manifest_sha256,
        bucket,
        release_id,
        reconciliation,
        deployment,
        read_bytes,
        expected_active=None,
        approved=False,
        recover=False,
    ):

        require(
            approved is True,
            "Explicit publication approval required",
        )

        require(
            expected_active is None
            or (
                isinstance(expected_active, list)
                and len(expected_active) == 6
                and all(isinstance(value, str) and value for value in expected_active)
            ),
            "Invalid expected active release",
        )

        require(
            deployment.get("workgroup_arn") == self.executor.workgroup_arn
            and deployment.get("database") == self.executor.database
            and deployment.get("namespace_arn")
            == getattr(self.journal, "namespace_arn", None),
            "Publication deployment mismatch",
        )

        inputs = {
            "approved_plan_sha256": approved_plan_sha256,
            "approved_manifest_sha256": approved_manifest_sha256,
            "bucket": bucket,
            "release_id": release_id,
        }

        plan = build_publication_plan(
            plan_bytes,
            manifest_bytes,
            **inputs,
            reconciliation=reconciliation,
            deployment=deployment,
        )

        operations = build_operations(
            plan_bytes,
            manifest_bytes,
            **inputs,
        )

        copy_plan = json.loads(plan_bytes)

        # One successor slot for the expected predecessor.
        # The target release is deliberately not part of this key.

        predecessor = fingerprint(expected_active)

        key = f'publication:{plan["namespace_arn"]}:' f"{predecessor}"

        sqls = list(plan["sqls"])

        sqls[0] = (
            f"-- reconciliation_sha256: " f'{plan["reconciliation_sha256"]}\n' + sqls[0]
        )

        operation_id = self.executor.operation_id(key)

        record = self._record(key, sqls)

        if record is None:

            self._verify_evidence(
                operations,
                copy_plan,
                reconciliation,
                read_bytes,
            )

            require(
                self._read_active() == expected_active,
                "Active predecessor mismatch",
            )

            result = self.executor.execute(
                key,
                sqls,
                approved=True,
            )

            require(
                result["status"] == "FINISHED",
                "Publication transaction incomplete",
            )

            statement_id = result["statement_id"]
            action = "EXECUTED"

        elif record["state"] == "FINISHED":

            require(
                bool(record["statement_id"]),
                "Missing publication completion evidence",
            )

            statement_id = record["statement_id"]
            action = "SKIPPED"

        else:

            require(
                recover is True,
                "Explicit publication recovery required",
            )

            statement_id = self._recover(record)
            action = "RECOVERED"

        # A committed transaction is not yet a verified publication.

        current = self._verify_activation(
            plan,
            copy_plan,
        )

        return {
            "schema_version": 1,
            "gold_release_id": release_id,
            "audit_id": plan["audit_id"],
            "plan_sha256": approved_plan_sha256,
            "manifest_sha256": approved_manifest_sha256,
            "workgroup_arn": self.executor.workgroup_arn,
            "namespace_arn": plan["namespace_arn"],
            "database": self.executor.database,
            "operation_id": operation_id,
            "statement_id": statement_id,
            "reconciliation_sha256": plan["reconciliation_sha256"],
            "sql_sha256": fingerprint(sqls),
            "previous_active": expected_active,
            "active_release": current,
            "action": action,
            "status": "PUBLISHED_VERIFIED",
        }
