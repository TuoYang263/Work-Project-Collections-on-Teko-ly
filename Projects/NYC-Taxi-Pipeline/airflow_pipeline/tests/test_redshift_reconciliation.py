"""Offline reconciliation tests."""

import hashlib
import io
import json

from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.redshift_copy_plan import (
    build_copy_plan,
)

from scripts.redshift_load_coordinator import (
    build_operations,
)

from scripts.redshift_reconciliation import (
    BUSINESS_METRICS,
    DataReconciliationGate,
    ReconciliationFailed,
    fetch_rows,
    normalize_type,
)

from scripts.redshift_sql_executor import (
    ExecutionJournal,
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


def encode_field(value):

    if value is None:

        return {"isNull": True}

    if type(value) is int:

        return {"longValue": value}

    return {"stringValue": value}


class FakeDataAPI:

    def __init__(self, plan):

        self.plan = plan

        self.submissions = []

        self.results = {}

        self.failure = None

    def execute_statement(self, **kwargs):

        sql = kwargs["Sql"]

        statement_id = f"statement-{len(self.submissions) + 1}"

        self.submissions.append(sql)

        table = next(
            item for item in self.plan["tables"] if item["staging_table"] in sql
        )

        first_table = table["table"] == TABLES[0]

        if "FROM svv_columns" in sql:

            rows = [
                [
                    field["name"],
                    index,
                    field["type"].lower(),
                    None,
                    None,
                    None,
                ]
                for index, field in enumerate(
                    table["columns"],
                    start=1,
                )
            ]

            if first_table:

                if self.failure == "schema":

                    rows[0][0] = "wrong_column"

                if self.failure == "missing":

                    rows = []

        else:

            count = table["expected_rows"]

            rows = [[count]]

            for _ in BUSINESS_METRICS[table["table"]]:

                rows[0].extend(
                    [
                        count,
                        str(count * 10),
                    ]
                )

            if first_table:

                if self.failure == "rows":

                    rows[0][0] += 1

                if self.failure == "metrics":

                    rows[0][2] = "999"

                if self.failure == "null":

                    rows[0][1] -= 1

        self.results[statement_id] = rows

        return {
            "Id": statement_id,
        }

    def describe_statement(self, Id):

        return {
            "Id": Id,
            "Status": "FINISHED",
            "HasResultSet": True,
        }

    def get_statement_result(
        self,
        Id,
        NextToken=None,
    ):

        rows = self.results[Id]

        return {
            "Records": [[encode_field(value) for value in row] for row in rows],
            "TotalNumRows": len(rows),
        }


@pytest.fixture
def environment(tmp_path):

    prefix = f"s3://{BUCKET}/serving/releases/{RELEASE}"

    digest = hashlib.sha256(RELEASE.encode()).hexdigest()[:12]

    files = {}

    tables = {}

    for name in TABLES:

        metrics = BUSINESS_METRICS[name]

        staging = f"{name}_r{digest}"

        columns = ["day", *metrics]

        data = {
            "day": [
                date(2023, 1, 1),
                date(2023, 1, 2),
                date(2023, 1, 3),
            ],
        }

        for metric in metrics:

            data[metric] = [5, 10, 15]

        frame = pa.table(data)

        evidence = []

        # Last table contains two Parquet files.

        parts = [frame.slice(0, 1), frame.slice(1)] if name == TABLES[-1] else [frame]

        for index, part in enumerate(parts):

            buffer = io.BytesIO()

            pq.write_table(
                part,
                buffer,
            )

            raw = buffer.getvalue()

            url = f"{prefix}/{name}/" f"part-{index:05d}-abcd.parquet"

            files[url] = raw

            evidence.append(
                {
                    "url": url,
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )

        fields = ['  "day" DATE']

        fields.extend(f'  "{metric}" BIGINT' for metric in metrics)

        ddl = f'CREATE TABLE nyc_stage."{staging}" (\n' + ",\n".join(fields) + "\n);"

        tables[name] = {
            "row_count": 3,
            "columns": columns,
            "staging_table": staging,
            "create_table_sql": ddl,
            "copy_manifest": (f"{prefix}/copy_manifests/{name}.json"),
            "files": evidence,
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

    manifest_bytes = json.dumps(
        manifest,
        sort_keys=True,
    ).encode()

    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    plan = build_copy_plan(
        manifest_bytes,
        approved_sha256=manifest_sha,
        bucket=BUCKET,
        release_id=RELEASE,
    )

    plan_bytes = (
        json.dumps(
            plan,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()

    inputs = {
        "plan_bytes": plan_bytes,
        "manifest_bytes": manifest_bytes,
        "approved_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "approved_manifest_sha256": manifest_sha,
        "bucket": BUCKET,
        "release_id": RELEASE,
    }

    client = FakeDataAPI(plan)

    journal = ExecutionJournal(tmp_path / "execution.sqlite3")

    executor = RedshiftSQLExecutor(
        client,
        journal,
        workgroup_arn=WORKGROUP,
        database="nyc_v2",
    )

    operations = build_operations(**inputs)

    # Seed simulated load completion evidence.

    for index, (key, sqls) in enumerate(operations):

        operation_id = executor.operation_id(key)

        journal.reserve(
            operation_id,
            key,
            fingerprint(sqls),
        )

        journal.update(
            operation_id,
            "SUBMITTED",
            statement_id=f"load-{index}",
        )

        journal.update(
            operation_id,
            "FINISHED",
        )

    gate = DataReconciliationGate(executor)

    inputs["read_bytes"] = files.__getitem__

    return gate, client, inputs, files


def test_reconciles_all_six_tables(environment):

    gate, client, inputs, _ = environment

    report = gate.run(
        **inputs,
        approved=True,
    )

    assert report["status"] == "RECONCILED"

    assert report["publication_allowed"] is False

    assert len(report["tables"]) == 6

    assert len(client.submissions) == 12

    assert all(item["status"] == "PASS" for item in report["tables"].values())

    assert sum(item["actual"]["row_count"] for item in report["tables"].values()) == 18

    assert (
        report["tables"]["od_corridor_daily"]["actual"]["metrics"]["trip_count"] == 30
    )


def test_each_audit_uses_fresh_queries(environment):

    gate, client, inputs, _ = environment

    first = gate.run(
        **inputs,
        approved=True,
    )

    second = gate.run(
        **inputs,
        approved=True,
    )

    assert first["audit_id"] != second["audit_id"]

    assert len(client.submissions) == 24


def test_reconciliation_requires_approval(environment):

    gate, client, inputs, _ = environment

    with pytest.raises(
        ReconciliationFailed,
        match="approval required",
    ):

        gate.run(**inputs)

    assert client.submissions == []


def test_incomplete_load_is_rejected(
    environment,
    tmp_path,
):

    gate, client, inputs, _ = environment

    journal = ExecutionJournal(tmp_path / "empty.sqlite3")

    executor = RedshiftSQLExecutor(
        client,
        journal,
        workgroup_arn=WORKGROUP,
        database="nyc_v2",
    )

    gate = DataReconciliationGate(executor)

    with pytest.raises(
        ReconciliationFailed,
        match="Load evidence",
    ):

        gate.run(
            **inputs,
            approved=True,
        )

    assert client.submissions == []


def test_same_size_source_mutation_is_rejected(
    environment,
):

    gate, client, inputs, files = environment

    url = next(iter(files))

    raw = files[url]

    files[url] = bytes([raw[0] ^ 1]) + raw[1:]

    with pytest.raises(
        ReconciliationFailed,
        match="SHA256 mismatch",
    ):

        gate.run(
            **inputs,
            approved=True,
        )

    assert client.submissions == []


@pytest.mark.parametrize(
    "failure,message",
    [
        ("rows", "Row count mismatch"),
        ("metrics", "Business metric mismatch"),
        ("null", "NULL business metric"),
        ("schema", "Schema mismatch"),
        ("missing", "Schema mismatch"),
    ],
)
def test_target_mismatch_blocks_publication(
    environment,
    failure,
    message,
):

    gate, client, inputs, _ = environment

    client.failure = failure

    with pytest.raises(
        ReconciliationFailed,
        match=message,
    ):

        gate.run(
            **inputs,
            approved=True,
        )

    assert len(client.submissions) <= 2


def test_result_pagination():

    class Client:

        def get_statement_result(
            self,
            Id,
            NextToken=None,
        ):

            if NextToken is None:

                return {
                    "Records": [[{"longValue": 10}]],
                    "NextToken": "page-2",
                    "TotalNumRows": 2,
                }

            return {
                "Records": [[{"longValue": 20}]],
                "TotalNumRows": 2,
            }

    assert fetch_rows(
        Client(),
        "statement-1",
    ) == [[10], [20]]


def test_repeated_pagination_token_is_rejected():

    class Client:

        def get_statement_result(self, **kwargs):

            return {
                "Records": [],
                "NextToken": "same-token",
            }

    with pytest.raises(
        ReconciliationFailed,
        match="pagination token",
    ):

        fetch_rows(
            Client(),
            "statement-1",
        )


def test_truncated_result_is_rejected():

    class Client:

        def get_statement_result(self, **kwargs):

            return {
                "Records": [[{"longValue": 10}]],
                "TotalNumRows": 2,
            }

    with pytest.raises(
        ReconciliationFailed,
        match="Incomplete query result",
    ):

        fetch_rows(
            Client(),
            "statement-1",
        )


@pytest.mark.parametrize(
    "args,expected",
    [
        (
            ("numeric", None, 12, 2),
            "DECIMAL(12,2)",
        ),
        (
            ("character varying", 65535, None, None),
            "VARCHAR(65535)",
        ),
        (
            ("timestamp without time zone", None, None, None),
            "TIMESTAMP",
        ),
        (
            ("double precision", None, None, None),
            "DOUBLE PRECISION",
        ),
    ],
)
def test_catalog_type_normalization(args, expected):

    assert normalize_type(*args) == expected
