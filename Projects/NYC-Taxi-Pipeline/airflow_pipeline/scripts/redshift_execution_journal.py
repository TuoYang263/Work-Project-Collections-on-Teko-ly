"""Cloud execution journal backed by DynamoDB."""

import re

from datetime import datetime, timezone
from typing import Protocol

from botocore.exceptions import ClientError

from scripts.redshift_sql_executor import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    ExecutionStopped,
)

NAMESPACE_ARN = re.compile(
    r"arn:aws:redshift-serverless:eu-central-1:"
    r"[0-9]{12}:namespace/"
    r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z"
)

STATE_ORDER = {
    "SUBMITTED": 1,
    "PICKED": 2,
    "STARTED": 3,
}

KNOWN_STATES = (
    ACTIVE_STATES
    | TERMINAL_STATES
    | {
        "PENDING_SUBMIT",
        "UNKNOWN",
    }
)


class Journal(Protocol):
    """Common interface for local and cloud journals."""

    def reserve(
        self,
        operation_id,
        operation_key,
        sql_sha256,
    ): ...

    def update(
        self,
        operation_id,
        state,
        *,
        statement_id=None,
        detail=None,
    ): ...

    def get(self, operation_id): ...


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def conditional_failure(error):
    return (
        error.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException"
    )


def validate_transition(previous, current):

    if previous not in KNOWN_STATES or current not in KNOWN_STATES:
        raise ExecutionStopped("Invalid execution state")

    if previous in TERMINAL_STATES:
        raise ExecutionStopped("Terminal state cannot be overwritten")

    if current == "PENDING_SUBMIT":
        raise ExecutionStopped("Cannot return to pending submission")

    if previous == "PENDING_SUBMIT":

        if current not in {"SUBMITTED", "UNKNOWN"}:
            raise ExecutionStopped("Invalid submission transition")

    if (
        previous in STATE_ORDER
        and current in STATE_ORDER
        and STATE_ORDER[current] < STATE_ORDER[previous]
    ):
        raise ExecutionStopped("Execution state cannot move backwards")


class DynamoDBExecutionJournal:

    def __init__(
        self,
        table,
        *,
        namespace_arn,
    ):

        if not isinstance(namespace_arn, str) or not NAMESPACE_ARN.fullmatch(
            namespace_arn
        ):
            raise ValueError("Invalid namespace ARN")

        self.table = table
        self.namespace_arn = namespace_arn

    def reserve(
        self,
        operation_id,
        operation_key,
        sql_sha256,
    ):
        """Create execution intent exactly once per key."""

        item = {
            "operation_id": operation_id,
            "operation_key": operation_key,
            "sql_sha256": sql_sha256,
            "namespace_arn": self.namespace_arn,
            "statement_id": None,
            "state": "PENDING_SUBMIT",
            "detail": None,
            "revision": 0,
            "updated_at": utc_now(),
        }

        try:

            self.table.put_item(
                Item=item,
                ConditionExpression=("attribute_not_exists(operation_id)"),
            )

        except ClientError as exc:

            if conditional_failure(exc):

                raise ExecutionStopped(
                    "Operation already recorded; " "inspect journal before retrying"
                ) from exc

            raise

    def get(self, operation_id):
        """Read the latest committed execution record."""

        response = self.table.get_item(
            Key={
                "operation_id": operation_id,
            },
            ConsistentRead=True,
        )

        record = response.get("Item")

        if record is None:
            return None

        if record.get("namespace_arn") != self.namespace_arn:
            raise ExecutionStopped("Journal namespace mismatch")

        return record

    def update(
        self,
        operation_id,
        state,
        *,
        statement_id=None,
        detail=None,
        expected_revision=None,
    ):
        """Update execution state using optimistic concurrency."""

        record = self.get(operation_id)

        if record is None:
            raise ExecutionStopped("Journal operation missing")

        revision = int(record["revision"])

        if expected_revision is not None and revision != expected_revision:
            raise ExecutionStopped("Journal revision mismatch")

        validate_transition(
            record["state"],
            state,
        )

        previous_id = record.get("statement_id")

        if (
            previous_id is not None
            and statement_id is not None
            and previous_id != statement_id
        ):
            raise ExecutionStopped("Statement ID cannot be replaced")

        final_id = statement_id if statement_id is not None else previous_id

        if state in (ACTIVE_STATES | TERMINAL_STATES):

            if not isinstance(final_id, str) or not final_id:
                raise ExecutionStopped("Missing statement ID")

        try:

            self.table.update_item(
                Key={
                    "operation_id": operation_id,
                },
                UpdateExpression=(
                    "SET #s = :next_state, "
                    "#v = :next_revision, "
                    "#sid = :statement_id, "
                    "#d = :detail, "
                    "#u = :updated_at"
                ),
                ConditionExpression=(
                    "attribute_exists(operation_id) "
                    "AND #v = :expected_revision "
                    "AND #ns = :namespace"
                ),
                ExpressionAttributeNames={
                    "#s": "state",
                    "#v": "revision",
                    "#sid": "statement_id",
                    "#d": "detail",
                    "#u": "updated_at",
                    "#ns": "namespace_arn",
                },
                ExpressionAttributeValues={
                    ":next_state": state,
                    ":next_revision": revision + 1,
                    ":expected_revision": revision,
                    ":statement_id": final_id,
                    ":detail": detail,
                    ":updated_at": utc_now(),
                    ":namespace": self.namespace_arn,
                },
            )

        except ClientError as exc:

            if conditional_failure(exc):

                raise ExecutionStopped(
                    "Concurrent journal modification; " "stop and inspect current state"
                ) from exc

            raise
