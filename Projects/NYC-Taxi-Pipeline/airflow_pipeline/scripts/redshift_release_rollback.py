"""R4.5D: evidence-bound rollback to a previous release."""

import json

from scripts.redshift_publication_coordinator import (
    PublicationCoordinator,
    active_identity,
    activation_request,
    require,
)
from scripts.redshift_publication_plan import build_publication_plan
from scripts.redshift_reconciliation import (
    build_schema_sql,
    build_metrics_sql,
    collect_source_metrics,
    validate_schema,
    validate_metrics,
)
from scripts.redshift_sql_executor import fingerprint

PLAN_FIELDS = (
    "plan_bytes",
    "manifest_bytes",
    "approved_plan_sha256",
    "approved_manifest_sha256",
    "bucket",
    "release_id",
    "reconciliation",
    "deployment",
)


def plan_inputs(inputs):
    return {name: inputs[name] for name in PLAN_FIELDS}


class ReleaseRollbackCoordinator(PublicationCoordinator):
    """Reuse the existing publication transaction and recovery."""

    def _verify_history(self, inputs, report):
        require(
            report.get("status") == "PUBLISHED_VERIFIED",
            "Missing verified publication history",
        )
        require("previous_active" in report, "Missing publication predecessor")
        previous_active = report["previous_active"]
        plan = build_publication_plan(
            **plan_inputs(inputs), expected_active=previous_active
        )
        require(
            plan["workgroup_arn"] == self.executor.workgroup_arn
            and plan["database"] == self.executor.database
            and plan["namespace_arn"] == getattr(self.journal, "namespace_arn", None),
            "Historical deployment mismatch",
        )
        expected_fields = {
            "gold_release_id": plan["gold_release_id"],
            "audit_id": plan["audit_id"],
            "activation_id": plan["activation_id"],
            "plan_sha256": plan["plan_sha256"],
            "manifest_sha256": plan["manifest_sha256"],
            "workgroup_arn": plan["workgroup_arn"],
            "namespace_arn": plan["namespace_arn"],
            "database": plan["database"],
            "reconciliation_sha256": plan["reconciliation_sha256"],
            "active_release": active_identity(plan),
        }
        for name, value in expected_fields.items():
            require(report.get(name) == value, f"Historical identity mismatch: {name}")
        key, sqls = activation_request(plan, previous_active)
        require(
            report.get("operation_id") == self.executor.operation_id(key),
            "Historical operation ID mismatch",
        )
        require(
            report.get("sql_sha256") == fingerprint(sqls),
            "Historical SQL fingerprint mismatch",
        )
        statement_id = report.get("statement_id")
        require(
            isinstance(statement_id, str) and bool(statement_id.strip()),
            "Missing historical statement ID",
        )
        self._require_finished(key, sqls, statement_id)
        return plan

    def _verify_rollback_target(self, inputs, reconciliation):
        """Check that the old physical tables remain usable."""
        copy_plan = json.loads(inputs["plan_bytes"])
        for table in copy_plan["tables"]:
            name = table["table"]
            expected = collect_source_metrics(table, inputs["read_bytes"])
            require(
                expected == reconciliation["tables"][name]["expected"],
                f"Rollback source mismatch: {name}",
            )
            schema_rows = self._query(build_schema_sql(table))
            validate_schema(table, schema_rows)
            metric_rows = self._query(build_metrics_sql(table))
            actual = validate_metrics(table, expected, metric_rows)
            require(
                actual == reconciliation["tables"][name]["actual"],
                f"Rollback target mismatch: {name}",
            )

    def run_rollback(
        self,
        *,
        previous_inputs,
        previous_publication,
        current_inputs,
        current_publication,
        fresh_reconciliation,
        approved=False,
        recover=False,
    ):
        require(approved is True, "Explicit rollback approval required")
        previous_plan = self._verify_history(previous_inputs, previous_publication)
        current_plan = self._verify_history(current_inputs, current_publication)
        previous_identity = active_identity(previous_plan)
        current_identity = active_identity(current_plan)
        require(
            previous_plan["gold_release_id"] != current_plan["gold_release_id"],
            "Rollback requires a different release",
        )
        require(
            current_publication["previous_active"] == previous_identity,
            "Rollback target is not the previous activation",
        )
        require(
            fresh_reconciliation.get("audit_id")
            not in {
                previous_plan["audit_id"],
                current_plan["audit_id"],
            },
            "Fresh rollback reconciliation required",
        )
        target = plan_inputs(previous_inputs)
        target["reconciliation"] = fresh_reconciliation
        rollback_plan = build_publication_plan(
            **target, expected_active=current_identity
        )
        require(
            rollback_plan["activation_id"] != previous_plan["activation_id"],
            "Rollback activation identity reused",
        )
        key, sqls = activation_request(rollback_plan, current_identity)
        record = self._record(key, sqls)
        if record is None:
            self._verify_activation(
                current_plan, json.loads(current_inputs["plan_bytes"])
            )
            self._verify_rollback_target(previous_inputs, fresh_reconciliation)
        # Recovery must use the same reconciliation evidence.
        result = self.run(
            **target,
            read_bytes=previous_inputs["read_bytes"],
            expected_active=current_identity,
            approved=True,
            recover=recover,
        )
        result.update(
            {
                "operation_type": "ROLLBACK",
                "rollback_from_release": current_plan["gold_release_id"],
                "rollback_to_release": previous_plan["gold_release_id"],
                "restored_from_activation": previous_plan["activation_id"],
            }
        )
        return result
