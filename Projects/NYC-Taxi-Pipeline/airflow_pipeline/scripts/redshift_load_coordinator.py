"""R4.2B: release-bound loading and controlled recovery."""

import hashlib
import json

from scripts.redshift_copy_plan import (
    build_copy_plan,
)

from scripts.redshift_sql_executor import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    KNOWN_STATES,
    ExecutionStopped,
    fingerprint,
)

RECOVERABLE_STATES = ACTIVE_STATES | {
    "UNKNOWN",
}


def build_operations(
    plan_bytes,
    manifest_bytes,
    *,
    approved_plan_sha256,
    approved_manifest_sha256,
    bucket,
    release_id,
):
    """Rebuild the approved plan before deriving operations."""

    actual_sha256 = hashlib.sha256(plan_bytes).hexdigest()

    if actual_sha256 != approved_plan_sha256:

        raise ValueError("Plan SHA256 mismatch")

    plan = build_copy_plan(
        manifest_bytes,
        approved_sha256=approved_manifest_sha256,
        bucket=bucket,
        release_id=release_id,
    )

    canonical = (
        json.dumps(
            plan,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")

    if plan_bytes != canonical:

        raise ValueError("Plan differs from rebuilt contract")

    plan_marker = f"-- plan_sha256: {approved_plan_sha256}\n"

    operations = [
        (
            f"{release_id}:create-schema:v1",
            [plan_marker + plan["create_schema_sql"]],
        )
    ]

    for table in plan["tables"]:

        operation_key = f'{release_id}:{table["table"]}:load'

        sqls = [
            plan_marker + table["create_table_sql"],
            table["copy_sql"],
        ]

        operations.append((operation_key, sqls))

    return operations


class ReleaseLoadCoordinator:
    """Requires a single active coordinator per target."""

    def __init__(self, executor):

        self.executor = executor
        self.journal = executor.journal

    def _record(
        self,
        operation_key,
        sqls,
    ):

        operation_id = self.executor.operation_id(operation_key)

        record = self.journal.get(operation_id)

        if record is None:
            return None

        if record["operation_key"] != operation_key or record[
            "sql_sha256"
        ] != fingerprint(sqls):

            raise ExecutionStopped(
                f"Journal SQL identity mismatch: " f"{operation_key}"
            )

        if record["state"] not in KNOWN_STATES:

            raise ExecutionStopped(f"Invalid journal state: " f"{operation_key}")

        if record["state"] == "FINISHED" and not record["statement_id"]:

            raise ExecutionStopped(f"Missing completion evidence: " f"{operation_key}")

        return record

    def _preflight(self, operations):
        """Execution history must form an ordered prefix."""

        unfinished_seen = False

        for operation_key, sqls in operations:

            record = self._record(
                operation_key,
                sqls,
            )

            if unfinished_seen and record is not None:

                raise ExecutionStopped("Non-contiguous execution history")

            if record is None or record["state"] != "FINISHED":

                unfinished_seen = True

    def _recover(self, record):
        """Inspect the original statement, never resubmit."""

        operation_id = record["operation_id"]
        statement_id = record["statement_id"]

        if not statement_id:

            raise ExecutionStopped("Missing statement ID; " "manual recovery required")

        if record["state"] not in RECOVERABLE_STATES:

            raise ExecutionStopped(
                f"Operation requires manual review: " f'{record["state"]}'
            )

        expected_revision = int(record["revision"])

        try:

            response = self.executor.client.describe_statement(Id=statement_id)

            if response.get("Id") != statement_id:

                raise ValueError("Statement ID mismatch")

            status = response.get("Status")

            if status not in (ACTIVE_STATES | TERMINAL_STATES):

                raise ValueError("Unexpected statement status")

        except Exception as exc:

            raise ExecutionStopped("Recovery inspection failed") from exc

        self.journal.update(
            operation_id,
            status,
            detail="RECOVERY_INSPECTION",
            expected_revision=expected_revision,
        )

        if status != "FINISHED":

            raise ExecutionStopped(f"Recovery not completed: {status}")

        return {
            "operation_id": operation_id,
            "statement_id": statement_id,
            "status": "FINISHED",
            "action": "RECOVERED",
        }

    def _run_operation(
        self,
        operation_key,
        sqls,
        *,
        recover,
    ):

        record = self._record(
            operation_key,
            sqls,
        )

        if record is None:

            result = self.executor.execute(
                operation_key,
                sqls,
                approved=True,
            )

            return {
                "operation_id": result["operation_id"],
                "statement_id": result["statement_id"],
                "status": result["status"],
                "action": "EXECUTED",
            }

        if record["state"] == "FINISHED":

            return {
                "operation_id": record["operation_id"],
                "statement_id": record["statement_id"],
                "status": "FINISHED",
                "action": "SKIPPED",
            }

        if recover is not True:

            raise ExecutionStopped(
                "Unfinished operation; " "explicit recovery required"
            )

        return self._recover(record)

    def run_release(
        self,
        plan_bytes,
        manifest_bytes,
        *,
        approved_plan_sha256,
        approved_manifest_sha256,
        bucket,
        release_id,
        approved=False,
        recover=False,
    ):

        if approved is not True:

            raise ExecutionStopped("Explicit release load approval required")

        operations = build_operations(
            plan_bytes,
            manifest_bytes,
            approved_plan_sha256=approved_plan_sha256,
            approved_manifest_sha256=approved_manifest_sha256,
            bucket=bucket,
            release_id=release_id,
        )

        self._preflight(operations)

        results = []

        for operation_key, sqls in operations:

            result = self._run_operation(
                operation_key,
                sqls,
                recover=recover,
            )

            if result["status"] != "FINISHED":

                raise ExecutionStopped(f"Operation incomplete: " f"{operation_key}")

            results.append(
                {
                    "operation_key": operation_key,
                    **result,
                }
            )

        return {
            "gold_release_id": release_id,
            "plan_sha256": approved_plan_sha256,
            "workgroup_arn": self.executor.workgroup_arn,
            "database": self.executor.database,
            "namespace_arn": getattr(
                self.journal,
                "namespace_arn",
                None,
            ),
            "status": "LOADED_PENDING_RECONCILIATION",
            "operations": results,
            "publication_allowed": False,
        }
