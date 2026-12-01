"""Offline coordinator tests for both journal backends."""

import hashlib
import json
import sqlite3

from copy import deepcopy

import pytest

from botocore.exceptions import ClientError

from scripts.redshift_copy_plan import build_copy_plan

from scripts.redshift_execution_journal import (
    DynamoDBExecutionJournal,
)

from scripts.redshift_load_coordinator import (
    ReleaseLoadCoordinator,
    build_operations,
)

from scripts.redshift_sql_executor import (
    ExecutionJournal,
    ExecutionStopped,
    RedshiftSQLExecutor,
    fingerprint,
)

from scripts.serving_snapshot_integrity import TABLES

BUCKET = "nyc-test-bucket"

RELEASE = "airflow-a521894129ca813bd8977d28"

WORKGROUP = (
    "arn:aws:redshift-serverless:eu-central-1:"
    "123456789012:workgroup/"
    "12345678-1234-1234-1234-123456789012"
)

NAMESPACE = (
    "arn:aws:redshift-serverless:eu-central-1:"
    "123456789012:namespace/"
    "87654321-4321-4321-4321-210987654321"
)


def conditional_error():

    return ClientError(
        {
            "Error": {
                "Code": "ConditionalCheckFailedException",
                "Message": "Condition rejected",
            }
        },
        "DynamoDB",
    )


class FakeTable:
    """In-memory simulation of the required DynamoDB contract."""

    def __init__(self):

        self.items = {}

    def put_item(
        self,
        Item,
        ConditionExpression,
    ):

        key = Item["operation_id"]

        if key in self.items:

            raise conditional_error()

        self.items[key] = deepcopy(Item)

    def get_item(
        self,
        Key,
        ConsistentRead,
    ):

        item = self.items.get(Key["operation_id"])

        if item is None:
            return {}

        return {"Item": deepcopy(item)}

    def update_item(
        self,
        Key,
        UpdateExpression,
        ConditionExpression,
        ExpressionAttributeNames,
        ExpressionAttributeValues,
    ):

        key = Key["operation_id"]

        item = self.items.get(key)

        values = ExpressionAttributeValues

        if (
            item is None
            or item["revision"] != values[":expected_revision"]
            or item["namespace_arn"] != values[":namespace"]
        ):

            raise conditional_error()

        item.update(
            {
                "state": values[":next_state"],
                "revision": values[":next_revision"],
                "statement_id": values[":statement_id"],
                "detail": values[":detail"],
                "updated_at": values[":updated_at"],
            }
        )


class FakeDataAPI:

    def __init__(self):

        self.submissions = []
        self.descriptions = []
        self.statuses = {}

        self.fail_poll_at = None
        self.fail_submit_at = None
        self.fail_statement_at = None

        self.on_describe = None

    def _submit(self, sqls):

        number = len(self.submissions) + 1

        statement_id = f"statement-{number}"

        self.submissions.append((statement_id, sqls))

        if number == self.fail_submit_at:

            raise ConnectionError("Submission response lost")

        self.statuses[statement_id] = (
            "FAILED" if number == self.fail_statement_at else "FINISHED"
        )

        return {"Id": statement_id}

    def execute_statement(self, **kwargs):

        return self._submit([kwargs["Sql"]])

    def batch_execute_statement(self, **kwargs):

        return self._submit(kwargs["Sqls"])

    def describe_statement(self, Id):

        self.descriptions.append(Id)

        number = int(Id.split("-")[-1])

        if number == self.fail_poll_at:

            raise ConnectionError("Polling unavailable")

        if self.on_describe is not None:

            self.on_describe(Id)

        return {
            "Id": Id,
            "Status": self.statuses[Id],
            "HasResultSet": False,
        }


def serialize_plan(plan):

    return (
        json.dumps(
            plan,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()


def make_inputs(manifest):

    raw = json.dumps(
        manifest,
        sort_keys=True,
    ).encode()

    manifest_sha = hashlib.sha256(raw).hexdigest()

    plan = build_copy_plan(
        raw,
        approved_sha256=manifest_sha,
        bucket=BUCKET,
        release_id=RELEASE,
    )

    plan_bytes = serialize_plan(plan)

    return {
        "plan_bytes": plan_bytes,
        "manifest_bytes": raw,
        "approved_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "approved_manifest_sha256": manifest_sha,
        "bucket": BUCKET,
        "release_id": RELEASE,
    }


@pytest.fixture
def inputs():

    prefix = f"s3://{BUCKET}/serving/releases/{RELEASE}"

    digest = hashlib.sha256(RELEASE.encode()).hexdigest()[:12]

    tables = {}

    for name in TABLES:

        staging = f"{name}_r{digest}"

        tables[name] = {
            "row_count": 3,
            "columns": ["day", "amount"],
            "staging_table": staging,
            "create_table_sql": (
                f'CREATE TABLE nyc_stage."{staging}" (\n'
                '  "day" DATE,\n'
                '  "amount" BIGINT\n'
                ");"
            ),
            "copy_manifest": (f"{prefix}/copy_manifests/{name}.json"),
            "files": [
                {
                    "url": (f"{prefix}/{name}/" "part-00000-abcd.parquet"),
                    "size_bytes": 42,
                    "sha256": "a" * 64,
                }
            ],
        }

    manifest = {
        "schema_version": 2,
        "gold_release_id": RELEASE,
        "r1_inventory_sha256": "b" * 64,
        "logical_window": {
            "start": "2023-01-01",
            "end_exclusive": "2023-04-01",
            "anchor": "PICKUP_DATETIME",
        },
        "gold_delta_versions": {name: 0 for name in TABLES},
        "tables": tables,
    }

    return make_inputs(manifest)


@pytest.fixture(params=["sqlite", "dynamodb"])
def environment(request, tmp_path):

    client = FakeDataAPI()

    if request.param == "sqlite":

        path = tmp_path / "executions.sqlite3"

        def open_journal():
            return ExecutionJournal(path)

    else:

        table = FakeTable()

        def open_journal():
            return DynamoDBExecutionJournal(
                table,
                namespace_arn=NAMESPACE,
            )

    def open_coordinator():

        executor = RedshiftSQLExecutor(
            client,
            open_journal(),
            workgroup_arn=WORKGROUP,
            database="nyc_v2",
        )

        return ReleaseLoadCoordinator(executor)

    return (
        open_coordinator(),
        client,
        open_coordinator,
    )


def test_load_and_skip_finished(
    environment,
    inputs,
):

    coordinator, client, reopen = environment

    report = coordinator.run_release(
        **inputs,
        approved=True,
    )

    assert len(client.submissions) == 7

    assert client.submissions[0][1][0].endswith(
        "CREATE SCHEMA IF NOT EXISTS nyc_stage;"
    )

    for _, sqls in client.submissions[1:]:

        assert len(sqls) == 2

        assert sqls[0].startswith("-- plan_sha256:")

        assert "\nCREATE TABLE" in sqls[0]

        assert sqls[1].startswith("COPY")

    assert all(item["action"] == "EXECUTED" for item in report["operations"])

    assert report["status"] == ("LOADED_PENDING_RECONCILIATION")

    assert report["publication_allowed"] is False

    report = reopen().run_release(
        **inputs,
        approved=True,
    )

    assert len(client.submissions) == 7

    assert all(item["action"] == "SKIPPED" for item in report["operations"])


def test_recover_original_statement(
    environment,
    inputs,
):

    coordinator, client, reopen = environment

    client.fail_poll_at = 3

    with pytest.raises(
        ExecutionStopped,
        match="Polling failed",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    assert len(client.submissions) == 3

    client.fail_poll_at = None

    recovered = reopen()

    with pytest.raises(
        ExecutionStopped,
        match="explicit recovery required",
    ):

        recovered.run_release(
            **inputs,
            approved=True,
        )

    report = recovered.run_release(
        **inputs,
        approved=True,
        recover=True,
    )

    actions = [item["action"] for item in report["operations"]]

    assert actions == [
        "SKIPPED",
        "SKIPPED",
        "RECOVERED",
        "EXECUTED",
        "EXECUTED",
        "EXECUTED",
        "EXECUTED",
    ]

    assert len(client.submissions) == 7

    assert client.descriptions.count("statement-3") == 2


def test_running_statement_blocks_remaining_tables(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    client.fail_poll_at = 3

    with pytest.raises(ExecutionStopped):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    client.fail_poll_at = None

    client.statuses["statement-3"] = "STARTED"

    with pytest.raises(
        ExecutionStopped,
        match="Recovery not completed",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
            recover=True,
        )

    assert len(client.submissions) == 3


def test_missing_statement_id_blocks_recovery(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    client.fail_submit_at = 3

    with pytest.raises(ExecutionStopped):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    with pytest.raises(
        ExecutionStopped,
        match="Missing statement ID",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
            recover=True,
        )

    assert len(client.submissions) == 3


def test_failed_operation_requires_manual_review(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    client.fail_statement_at = 3

    with pytest.raises(ExecutionStopped):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    with pytest.raises(
        ExecutionStopped,
        match="manual review",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
            recover=True,
        )

    assert len(client.submissions) == 3


def test_execution_requires_approval(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    with pytest.raises(
        ExecutionStopped,
        match="approval required",
    ):

        coordinator.run_release(**inputs)

    assert client.submissions == []


def test_modified_plan_is_rejected(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    plan = json.loads(inputs["plan_bytes"])

    plan["tables"][0]["copy_sql"] = "SELECT 1;"

    raw = serialize_plan(plan)

    inputs["plan_bytes"] = raw

    inputs["approved_plan_sha256"] = hashlib.sha256(raw).hexdigest()

    with pytest.raises(
        ValueError,
        match="rebuilt contract",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    assert client.submissions == []


def test_changed_release_contract_is_rejected(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    coordinator.run_release(
        **inputs,
        approved=True,
    )

    manifest = json.loads(inputs["manifest_bytes"])

    manifest["tables"][TABLES[0]]["row_count"] += 1

    changed = make_inputs(manifest)

    with pytest.raises(
        ExecutionStopped,
        match="SQL identity mismatch",
    ):

        coordinator.run_release(
            **changed,
            approved=True,
        )

    assert len(client.submissions) == 7


def test_non_contiguous_history_is_rejected(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    key, sqls = build_operations(**inputs)[2]

    operation_id = coordinator.executor.operation_id(key)

    journal = coordinator.journal

    journal.reserve(
        operation_id,
        key,
        fingerprint(sqls),
    )

    journal.update(
        operation_id,
        "SUBMITTED",
        statement_id="statement-old",
    )

    journal.update(
        operation_id,
        "FINISHED",
    )

    with pytest.raises(
        ExecutionStopped,
        match="Non-contiguous",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    assert client.submissions == []


def test_stale_recovery_observation_is_rejected(
    environment,
    inputs,
):

    coordinator, client, _ = environment

    client.fail_poll_at = 3

    with pytest.raises(ExecutionStopped):

        coordinator.run_release(
            **inputs,
            approved=True,
        )

    client.fail_poll_at = None

    key, _ = build_operations(**inputs)[2]

    operation_id = coordinator.executor.operation_id(key)

    journal = coordinator.journal

    before = journal.get(operation_id)

    def concurrent_update(statement_id):

        assert statement_id == "statement-3"

        journal.update(
            operation_id,
            "UNKNOWN",
            detail="OTHER_WORKER_UPDATE",
            expected_revision=int(before["revision"]),
        )

    client.on_describe = concurrent_update

    with pytest.raises(
        ExecutionStopped,
        match="revision mismatch",
    ):

        coordinator.run_release(
            **inputs,
            approved=True,
            recover=True,
        )

    after = journal.get(operation_id)

    assert after["state"] == "UNKNOWN"

    assert after["revision"] == (before["revision"] + 1)

    assert after["detail"] == "OTHER_WORKER_UPDATE"

    assert len(client.submissions) == 3


def test_existing_sqlite_journal_is_migrated(tmp_path):

    path = tmp_path / "old.sqlite3"

    conn = sqlite3.connect(path)

    try:

        conn.execute("""
            CREATE TABLE executions (
                operation_id TEXT PRIMARY KEY,
                operation_key TEXT NOT NULL,
                sql_sha256 TEXT NOT NULL,
                statement_id TEXT,
                state TEXT NOT NULL,
                detail TEXT,
                updated_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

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
                "existing",
                "old-operation",
                "a" * 64,
                "PENDING_SUBMIT",
            ),
        )

        conn.commit()

    finally:

        conn.close()

    journal = ExecutionJournal(path)

    record = journal.get("existing")

    assert record["state"] == "PENDING_SUBMIT"

    assert record["revision"] == 0

    journal.update(
        "existing",
        "UNKNOWN",
        expected_revision=0,
    )

    assert journal.get("existing")["revision"] == 1

    reopened = ExecutionJournal(path)

    assert reopened.get("existing")["revision"] == 1
