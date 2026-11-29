"""Offline tests for the DynamoDB journal adapter."""

from unittest.mock import Mock

import pytest

from botocore.exceptions import ClientError

from scripts.redshift_execution_journal import (
    DynamoDBExecutionJournal,
)

from scripts.redshift_sql_executor import (
    ExecutionStopped,
)

NAMESPACE = (
    "arn:aws:redshift-serverless:eu-central-1:"
    "123456789012:namespace/"
    "12345678-1234-1234-1234-123456789012"
)

OPERATION = "a" * 64
SQL_SHA = "b" * 64
KEY = "release-001:trip_summary_hourly:load"


def aws_error(
    code="ConditionalCheckFailedException",
):
    return ClientError(
        {
            "Error": {
                "Code": code,
                "Message": "Simulated AWS error",
            },
        },
        "DynamoDB",
    )


@pytest.fixture
def environment():

    table = Mock()

    record = {
        "operation_id": OPERATION,
        "operation_key": KEY,
        "sql_sha256": SQL_SHA,
        "namespace_arn": NAMESPACE,
        "statement_id": "statement-001",
        "state": "STARTED",
        "detail": None,
        "revision": 3,
    }

    table.get_item.return_value = {
        "Item": record,
    }

    journal = DynamoDBExecutionJournal(
        table,
        namespace_arn=NAMESPACE,
    )

    return journal, table, record


def test_reserve_uses_conditional_write(environment):

    journal, table, _ = environment

    journal.reserve(
        OPERATION,
        KEY,
        SQL_SHA,
    )

    params = table.put_item.call_args.kwargs
    item = params["Item"]

    assert item["state"] == "PENDING_SUBMIT"
    assert item["revision"] == 0
    assert item["namespace_arn"] == NAMESPACE

    assert params["ConditionExpression"] == ("attribute_not_exists(operation_id)")


def test_duplicate_reservation_is_rejected(environment):

    journal, table, _ = environment

    table.put_item.side_effect = aws_error()

    with pytest.raises(
        ExecutionStopped,
        match="already recorded",
    ):
        journal.reserve(
            OPERATION,
            KEY,
            SQL_SHA,
        )


def test_access_denied_is_not_duplicate(environment):

    journal, table, _ = environment

    table.put_item.side_effect = aws_error("AccessDeniedException")

    with pytest.raises(ClientError):
        journal.reserve(
            OPERATION,
            KEY,
            SQL_SHA,
        )


def test_get_uses_strongly_consistent_read(environment):

    journal, table, record = environment

    assert journal.get(OPERATION) == record

    table.get_item.assert_called_once_with(
        Key={
            "operation_id": OPERATION,
        },
        ConsistentRead=True,
    )


def test_namespace_mismatch_is_rejected(environment):

    journal, _, record = environment

    record["namespace_arn"] = "old-namespace"

    with pytest.raises(
        ExecutionStopped,
        match="namespace mismatch",
    ):
        journal.get(OPERATION)


def test_update_uses_revision_condition(environment):

    journal, table, _ = environment

    journal.update(
        OPERATION,
        "FINISHED",
    )

    params = table.update_item.call_args.kwargs
    values = params["ExpressionAttributeValues"]

    assert values[":expected_revision"] == 3
    assert values[":next_revision"] == 4
    assert values[":next_state"] == "FINISHED"

    assert values[":statement_id"] == ("statement-001")

    assert "#v = :expected_revision" in params["ConditionExpression"]


def test_concurrent_update_stops(environment):

    journal, table, _ = environment

    table.update_item.side_effect = aws_error()

    with pytest.raises(
        ExecutionStopped,
        match="Concurrent journal modification",
    ):
        journal.update(
            OPERATION,
            "FINISHED",
        )


def test_stale_revision_is_rejected(environment):

    journal, table, _ = environment

    with pytest.raises(
        ExecutionStopped,
        match="revision mismatch",
    ):
        journal.update(
            OPERATION,
            "FINISHED",
            expected_revision=2,
        )

    table.update_item.assert_not_called()


@pytest.mark.parametrize(
    "state",
    ["FINISHED", "FAILED", "ABORTED"],
)
def test_terminal_state_cannot_be_overwritten(
    environment,
    state,
):

    journal, table, record = environment

    record["state"] = state

    with pytest.raises(
        ExecutionStopped,
        match="Terminal state",
    ):
        journal.update(
            OPERATION,
            "UNKNOWN",
        )

    table.update_item.assert_not_called()


def test_backward_transition_is_rejected(environment):

    journal, table, _ = environment

    with pytest.raises(
        ExecutionStopped,
        match="cannot move backwards",
    ):
        journal.update(
            OPERATION,
            "SUBMITTED",
        )

    table.update_item.assert_not_called()


def test_statement_id_cannot_be_replaced(environment):

    journal, table, _ = environment

    with pytest.raises(
        ExecutionStopped,
        match="cannot be replaced",
    ):
        journal.update(
            OPERATION,
            "FINISHED",
            statement_id="different-statement",
        )

    table.update_item.assert_not_called()


def test_unknown_state_can_be_recovered(environment):

    journal, table, record = environment

    record["state"] = "UNKNOWN"

    journal.update(
        OPERATION,
        "FINISHED",
        expected_revision=3,
    )

    values = table.update_item.call_args.kwargs["ExpressionAttributeValues"]

    assert values[":next_state"] == "FINISHED"
    assert values[":statement_id"] == "statement-001"


def test_missing_record_cannot_be_updated(environment):

    journal, table, _ = environment

    table.get_item.return_value = {}

    with pytest.raises(
        ExecutionStopped,
        match="operation missing",
    ):
        journal.update(
            OPERATION,
            "FINISHED",
        )

    table.update_item.assert_not_called()


def test_finished_requires_statement_id(environment):

    journal, table, record = environment

    record["statement_id"] = None

    with pytest.raises(
        ExecutionStopped,
        match="Missing statement ID",
    ):
        journal.update(
            OPERATION,
            "FINISHED",
        )

    table.update_item.assert_not_called()
