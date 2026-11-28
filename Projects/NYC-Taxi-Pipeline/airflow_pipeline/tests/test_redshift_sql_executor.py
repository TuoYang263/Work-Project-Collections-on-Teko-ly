"""Offline tests for Redshift Data API execution and recovery."""

import pytest

from scripts.redshift_sql_executor import (
    ExecutionJournal,
    ExecutionStopped,
    RedshiftSQLExecutor,
)

WORKGROUP = (
    "arn:aws:redshift-serverless:eu-central-1:"
    "123456789012:workgroup/"
    "12345678-1234-1234-1234-123456789012"
)

OPERATION = "release-001:trip_summary_hourly:load"

SQL = [
    "CREATE TABLE nyc_stage.example (id BIGINT);",
    "COPY nyc_stage.example FROM 's3://test/data';",
]


class FakeClock:

    def __init__(self):
        self.now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeDataAPI:

    def __init__(self):

        self.statuses = [
            "SUBMITTED",
            "STARTED",
            "FINISHED",
        ]

        self.submissions = []
        self.descriptions = []
        self.cancellations = []

        self.submit_error = False
        self.poll_error = False
        self.cancel_error = False

        self.cancel_status = True
        self.statement_id = "statement-001"

    def execute_statement(self, **kwargs):

        return self._submit(
            "single",
            kwargs,
        )

    def batch_execute_statement(self, **kwargs):

        return self._submit(
            "batch",
            kwargs,
        )

    def _submit(self, mode, kwargs):

        self.submissions.append((mode, kwargs))

        if self.submit_error:
            raise ConnectionError("Response lost")

        return {"Id": self.statement_id}

    def describe_statement(self, **kwargs):

        self.descriptions.append(kwargs)

        if self.poll_error:
            raise ConnectionError("Polling unavailable")

        status = self.statuses.pop(0) if self.statuses else "STARTED"

        return {
            "Id": self.statement_id,
            "Status": status,
            "ResultRows": 1,
            "HasResultSet": True,
        }

    def cancel_statement(self, **kwargs):

        self.cancellations.append(kwargs)

        if self.cancel_error:
            raise ConnectionError("Cancellation unavailable")

        return {"Status": self.cancel_status}


@pytest.fixture
def environment(tmp_path):

    client = FakeDataAPI()

    journal = ExecutionJournal(tmp_path / "executions.sqlite3")

    clock = FakeClock()

    executor = RedshiftSQLExecutor(
        client,
        journal,
        workgroup_arn=WORKGROUP,
        database="nyc_v2",
        timeout_seconds=5,
        poll_seconds=1,
        clock=clock.monotonic,
        sleep=clock.sleep,
    )

    return executor, client, journal


def test_single_statement_success(environment):

    executor, client, journal = environment

    result = executor.execute(
        OPERATION,
        ["SELECT 1;"],
        approved=True,
    )

    operation_id = executor.operation_id(OPERATION)

    assert result["status"] == "FINISHED"

    assert len(client.submissions) == 1
    assert len(client.descriptions) == 3

    mode, params = client.submissions[0]

    assert mode == "single"
    assert params["Sql"] == "SELECT 1;"
    assert params["WorkgroupName"] == WORKGROUP
    assert params["ClientToken"] == operation_id

    record = journal.get(operation_id)

    assert record["state"] == "FINISHED"
    assert record["statement_id"] == "statement-001"


def test_batch_preserves_statement_order(environment):

    executor, client, _ = environment

    executor.execute(
        OPERATION,
        SQL,
        approved=True,
    )

    mode, params = client.submissions[0]

    assert mode == "batch"
    assert params["Sqls"] == SQL

    assert len(client.submissions) == 1


def test_execution_requires_approval(environment):

    executor, client, journal = environment

    with pytest.raises(
        ExecutionStopped,
        match="approval required",
    ):
        executor.execute(
            OPERATION,
            SQL,
        )

    assert client.submissions == []

    assert journal.get(executor.operation_id(OPERATION)) is None


def test_duplicate_operation_is_blocked(environment):

    executor, client, _ = environment

    executor.execute(
        OPERATION,
        SQL,
        approved=True,
    )

    with pytest.raises(
        ExecutionStopped,
        match="already recorded",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    assert len(client.submissions) == 1


def test_changed_sql_cannot_bypass_duplicate_guard(
    environment,
):

    executor, client, _ = environment

    executor.execute(
        OPERATION,
        SQL,
        approved=True,
    )

    with pytest.raises(
        ExecutionStopped,
        match="already recorded",
    ):
        executor.execute(
            OPERATION,
            ["SELECT 2;"],
            approved=True,
        )

    assert len(client.submissions) == 1


def test_submission_error_blocks_retry(environment):

    executor, client, journal = environment

    client.submit_error = True

    with pytest.raises(
        ExecutionStopped,
        match="Submission outcome unknown",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    record = journal.get(executor.operation_id(OPERATION))

    assert record["state"] == "UNKNOWN"
    assert record["statement_id"] is None

    with pytest.raises(
        ExecutionStopped,
        match="already recorded",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    assert len(client.submissions) == 1


def test_missing_statement_id(environment):

    executor, client, journal = environment

    client.statement_id = None

    with pytest.raises(
        ExecutionStopped,
        match="Submission outcome unknown",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    record = journal.get(executor.operation_id(OPERATION))

    assert record["state"] == "UNKNOWN"


def test_polling_failure_preserves_statement_id(
    environment,
):

    executor, client, journal = environment

    client.poll_error = True

    with pytest.raises(
        ExecutionStopped,
        match="Polling failed",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    record = journal.get(executor.operation_id(OPERATION))

    assert record["state"] == "UNKNOWN"
    assert record["statement_id"] == "statement-001"


@pytest.mark.parametrize(
    "status",
    ["FAILED", "ABORTED"],
)
def test_terminal_failure(environment, status):

    executor, client, journal = environment

    client.statuses = [status]

    with pytest.raises(
        ExecutionStopped,
        match=status,
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    record = journal.get(executor.operation_id(OPERATION))

    assert record["state"] == status
    assert len(client.submissions) == 1


@pytest.mark.parametrize(
    "cancel_status,cancel_error,expected_detail",
    [
        (
            True,
            False,
            "TIMEOUT_CANCEL_ACKNOWLEDGED",
        ),
        (
            False,
            False,
            "TIMEOUT_CANCEL_NOT_CONFIRMED",
        ),
        (
            False,
            True,
            "TIMEOUT_CANCEL_ERROR:ConnectionError",
        ),
    ],
)
def test_timeout_never_assumes_rollback(
    environment,
    cancel_status,
    cancel_error,
    expected_detail,
):

    executor, client, journal = environment

    client.statuses = []
    client.cancel_status = cancel_status
    client.cancel_error = cancel_error

    with pytest.raises(
        ExecutionStopped,
        match="timed out",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    record = journal.get(executor.operation_id(OPERATION))

    assert record["state"] == "UNKNOWN"
    assert record["detail"] == expected_detail

    assert len(client.cancellations) == 1
    assert len(client.submissions) == 1
    assert len(client.descriptions) == 5


def test_unknown_status_fails_closed(environment):

    executor, client, journal = environment

    client.statuses = ["UNEXPECTED"]

    with pytest.raises(
        ExecutionStopped,
        match="Polling failed",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    record = journal.get(executor.operation_id(OPERATION))

    assert record["state"] == "UNKNOWN"


def test_journal_survives_executor_restart(
    environment,
):

    executor, client, journal = environment

    executor.execute(
        OPERATION,
        SQL,
        approved=True,
    )

    reopened = ExecutionJournal(journal.path)

    new_executor = RedshiftSQLExecutor(
        client,
        reopened,
        workgroup_arn=WORKGROUP,
        database="nyc_v2",
    )

    with pytest.raises(
        ExecutionStopped,
        match="already recorded",
    ):
        new_executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    assert len(client.submissions) == 1


def test_pending_submission_survives_restart(
    environment,
):

    executor, client, journal = environment

    operation_id = executor.operation_id(OPERATION)

    journal.reserve(
        operation_id,
        OPERATION,
        "a" * 64,
    )

    with pytest.raises(
        ExecutionStopped,
        match="already recorded",
    ):
        executor.execute(
            OPERATION,
            SQL,
            approved=True,
        )

    assert client.submissions == []

    assert journal.get(operation_id)["state"] == "PENDING_SUBMIT"


@pytest.mark.parametrize(
    "sqls",
    [
        [],
        [" "],
        [None],
        ["SELECT 1;"] * 41,
    ],
)
def test_invalid_sql_input(environment, sqls):

    executor, client, _ = environment

    with pytest.raises(
        ValueError,
        match="Invalid SQL",
    ):
        executor.execute(
            OPERATION,
            sqls,
            approved=True,
        )

    assert client.submissions == []
