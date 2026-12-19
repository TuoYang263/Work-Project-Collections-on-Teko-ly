"""R4.2A: bounded Redshift Data API execution with durable evidence."""

import hashlib
import json
import math
import re
import sqlite3
import time

from contextlib import closing
from pathlib import Path

WORKGROUP_ARN = re.compile(
    r"arn:aws:redshift-serverless:eu-central-1:"
    r"[0-9]{12}:workgroup/"
    r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z"
)

NAMESPACE_ARN = re.compile(
    r"arn:aws:redshift-serverless:eu-central-1:"
    r"[0-9]{12}:namespace/"
    r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z"
)

ACTIVE_STATES = {
    "SUBMITTED",
    "PICKED",
    "STARTED",
}

TERMINAL_STATES = {
    "FINISHED",
    "FAILED",
    "ABORTED",
}


class ExecutionStopped(RuntimeError):
    """Execution cannot safely proceed."""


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


def validate_transition(previous, current):

    if previous not in KNOWN_STATES or current not in KNOWN_STATES:
        raise ExecutionStopped("Invalid execution state")

    if previous in TERMINAL_STATES:
        raise ExecutionStopped("Terminal state cannot be overwritten")

    if current == "PENDING_SUBMIT":
        raise ExecutionStopped("Cannot return to pending submission")

    if previous == "PENDING_SUBMIT" and current not in {"SUBMITTED", "UNKNOWN"}:
        raise ExecutionStopped("Invalid submission transition")

    if (
        previous in STATE_ORDER
        and current in STATE_ORDER
        and STATE_ORDER[current] < STATE_ORDER[previous]
    ):
        raise ExecutionStopped("Execution state cannot move backwards")


def fingerprint(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


class ExecutionJournal:
    """Persistent local execution state backed by SQLite."""

    def __init__(self, path):

        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with closing(sqlite3.connect(self.path)) as conn:

            with conn:

                conn.execute("BEGIN IMMEDIATE")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS executions (
                        operation_id TEXT PRIMARY KEY,
                        operation_key TEXT NOT NULL,
                        sql_sha256 TEXT NOT NULL,
                        statement_id TEXT,
                        state TEXT NOT NULL,
                        detail TEXT,
                        revision INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                            DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                columns = {
                    row[1] for row in conn.execute("PRAGMA table_info(executions)")
                }

                if "revision" not in columns:

                    conn.execute("""
                        ALTER TABLE executions
                        ADD COLUMN revision
                        INTEGER NOT NULL DEFAULT 0
                    """)

    def reserve(
        self,
        operation_id,
        operation_key,
        sql_sha256,
    ):

        try:

            with closing(sqlite3.connect(self.path)) as conn:

                with conn:

                    conn.execute(
                        """
                        INSERT INTO executions (
                            operation_id,
                            operation_key,
                            sql_sha256,
                            state
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            operation_id,
                            operation_key,
                            sql_sha256,
                            "PENDING_SUBMIT",
                        ),
                    )

        except sqlite3.IntegrityError as exc:

            raise ExecutionStopped(
                "Operation already recorded; " "inspect journal before retrying"
            ) from exc

    def update(
        self,
        operation_id,
        state,
        *,
        statement_id=None,
        detail=None,
        expected_revision=None,
    ):

        with closing(sqlite3.connect(self.path)) as conn:

            conn.row_factory = sqlite3.Row

            with conn:

                conn.execute("BEGIN IMMEDIATE")

                record = conn.execute(
                    """
                    SELECT *
                    FROM executions
                    WHERE operation_id = ?
                    """,
                    (operation_id,),
                ).fetchone()

                if record is None:

                    raise ExecutionStopped("Journal operation missing")

                revision = record["revision"]

                if expected_revision is not None and revision != expected_revision:
                    raise ExecutionStopped("Journal revision mismatch")

                validate_transition(
                    record["state"],
                    state,
                )

                previous_id = record["statement_id"]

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

                cursor = conn.execute(
                    """
                    UPDATE executions
                    SET state = ?,
                        statement_id = ?,
                        detail = ?,
                        revision = revision + 1,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE operation_id = ?
                      AND revision = ?
                    """,
                    (
                        state,
                        final_id,
                        detail,
                        operation_id,
                        revision,
                    ),
                )

                if cursor.rowcount != 1:

                    raise ExecutionStopped("Concurrent journal modification")

    def get(self, operation_id):

        with closing(sqlite3.connect(self.path)) as conn:

            conn.row_factory = sqlite3.Row

            row = conn.execute(
                """
                SELECT *
                FROM executions
                WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()

            return dict(row) if row else None


class RedshiftSQLExecutor:

    def __init__(
        self,
        client,
        journal,
        *,
        workgroup_arn,
        database,
        timeout_seconds=120,
        poll_seconds=2,
        clock=time.monotonic,
        sleep=time.sleep,
    ):

        if not WORKGROUP_ARN.fullmatch(workgroup_arn):
            raise ValueError("Invalid workgroup ARN")

        if not isinstance(database, str) or not database.strip():
            raise ValueError("Invalid database")

        if (
            not math.isfinite(timeout_seconds)
            or not math.isfinite(poll_seconds)
            or timeout_seconds <= 0
            or poll_seconds <= 0
        ):
            raise ValueError("Invalid execution timing")

        self.client = client
        self.journal = journal

        self.workgroup_arn = workgroup_arn
        self.database = database

        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds

        self.clock = clock
        self.sleep = sleep

    def operation_id(self, operation_key):

        return fingerprint(
            {
                "workgroup": self.workgroup_arn,
                "database": self.database,
                "operation": operation_key,
            }
        )

    def execute(
        self,
        operation_key,
        sqls,
        *,
        approved=False,
    ):

        if approved is not True:
            raise ExecutionStopped("Explicit execution approval required")

        if not isinstance(operation_key, str) or not operation_key.strip():
            raise ValueError("Invalid operation key")

        if (
            not isinstance(sqls, (list, tuple))
            or not 1 <= len(sqls) <= 40
            or not all(isinstance(sql, str) and sql.strip() for sql in sqls)
        ):
            raise ValueError("Invalid SQL statements")

        sqls = list(sqls)

        operation_id = self.operation_id(operation_key)

        sql_sha256 = fingerprint(sqls)

        # Persist intent before the first remote side effect.

        self.journal.reserve(
            operation_id,
            operation_key,
            sql_sha256,
        )

        deadline = self.clock() + self.timeout_seconds

        params = {
            "WorkgroupName": self.workgroup_arn,
            "Database": self.database,
            "ClientToken": operation_id,
            "StatementName": f"nyc-v2-{operation_id}",
        }

        try:

            if len(sqls) == 1:

                response = self.client.execute_statement(
                    Sql=sqls[0],
                    **params,
                )

            else:

                response = self.client.batch_execute_statement(
                    Sqls=sqls,
                    **params,
                )

            statement_id = response.get("Id")

            if not isinstance(statement_id, str) or not statement_id:
                raise ValueError("Missing statement ID")

        except Exception as exc:

            self.journal.update(
                operation_id,
                "UNKNOWN",
                detail=type(exc).__name__,
            )

            raise ExecutionStopped(
                "Submission outcome unknown; " "do not resubmit"
            ) from exc

        self.journal.update(
            operation_id,
            "SUBMITTED",
            statement_id=statement_id,
        )

        return self._wait(
            operation_id,
            statement_id,
            deadline,
        )

    def _wait(
        self,
        operation_id,
        statement_id,
        deadline,
    ):

        while True:

            remaining = deadline - self.clock()

            if remaining <= 0:

                self._cancel(
                    operation_id,
                    statement_id,
                )

                raise ExecutionStopped(
                    "Execution timed out; " "final outcome not confirmed"
                )

            try:

                result = self.client.describe_statement(Id=statement_id)

                if result.get("Id") != statement_id:
                    raise ValueError("Statement ID mismatch")

                status = result.get("Status")

                if status not in (ACTIVE_STATES | TERMINAL_STATES):
                    raise ValueError("Unexpected statement status")

            except Exception as exc:

                self.journal.update(
                    operation_id,
                    "UNKNOWN",
                    detail=type(exc).__name__,
                )

                raise ExecutionStopped(
                    "Polling failed; " "execution outcome unknown"
                ) from exc

            self.journal.update(
                operation_id,
                status,
            )

            if status == "FINISHED":

                return {
                    "operation_id": operation_id,
                    "statement_id": statement_id,
                    "status": status,
                    "result_rows": result.get("ResultRows"),
                    "has_result_set": result.get("HasResultSet"),
                }

            if status in {"FAILED", "ABORTED"}:

                raise ExecutionStopped(f"Statement ended with {status}")

            remaining = max(
                0,
                deadline - self.clock(),
            )

            self.sleep(min(self.poll_seconds, remaining))

    def _cancel(
        self,
        operation_id,
        statement_id,
    ):

        # A cancellation request is not proof of rollback.

        self.journal.update(
            operation_id,
            "UNKNOWN",
            detail="TIMEOUT",
        )

        try:

            response = self.client.cancel_statement(Id=statement_id)

            detail = (
                "TIMEOUT_CANCEL_ACKNOWLEDGED"
                if response.get("Status") is True
                else "TIMEOUT_CANCEL_NOT_CONFIRMED"
            )

        except Exception as exc:

            detail = "TIMEOUT_CANCEL_ERROR:" + type(exc).__name__

        self.journal.update(
            operation_id,
            "UNKNOWN",
            detail=detail,
        )
