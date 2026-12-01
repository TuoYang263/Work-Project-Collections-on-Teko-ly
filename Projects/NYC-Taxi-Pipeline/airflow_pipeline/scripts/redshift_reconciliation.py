"""R4.3: reconcile sealed source data with Redshift staging."""

import hashlib
import io
import json

from pathlib import Path
from uuid import uuid4

from scripts.redshift_load_coordinator import (
    build_operations,
)

from scripts.redshift_sql_executor import (
    ExecutionStopped,
    fingerprint,
)

BUSINESS_METRICS = {
    "trip_summary_hourly": ("trip_count",),
    "zone_summary_pickup_daily": ("trip_count",),
    "zone_summary_dropoff_daily": ("trip_count",),
    "flow_imbalance_daily": (
        "pickup_count",
        "dropoff_count",
    ),
    "airport_economics_daily": ("trip_count",),
    "od_corridor_daily": ("trip_count",),
}


INTEGER_TYPES = {
    "BIGINT",
    "INTEGER",
    "SMALLINT",
}


class ReconciliationFailed(ExecutionStopped):
    """The release cannot proceed to publication."""


def require(condition, message):

    if not condition:

        raise ReconciliationFailed(message)


def metric_names(table):

    metrics = BUSINESS_METRICS[table["table"]]

    columns = {field["name"]: field["type"] for field in table["columns"]}

    require(
        all(columns.get(name) in INTEGER_TYPES for name in metrics),
        f'Missing integer business metric: {table["table"]}',
    )

    return metrics


def collect_source_metrics(table, read_bytes):
    """Read only verified Parquet bytes."""

    import pyarrow.parquet as pq

    metrics = metric_names(table)

    rows = 0

    totals = {name: 0 for name in metrics}

    expected_columns = [field["name"] for field in table["columns"]]

    for file in table["files"]:

        raw = read_bytes(file["url"])

        require(
            len(raw) == file["size_bytes"],
            "Source file size mismatch",
        )

        require(
            hashlib.sha256(raw).hexdigest() == file["sha256"],
            "Source file SHA256 mismatch",
        )

        parquet = pq.ParquetFile(io.BytesIO(raw))

        require(
            parquet.schema_arrow.names == expected_columns,
            "Source column order mismatch",
        )

        frame = parquet.read(columns=list(metrics))

        rows += frame.num_rows

        for name in metrics:

            values = frame[name].to_pylist()

            require(
                all(type(value) is int for value in values),
                f"Invalid source metric: {name}",
            )

            totals[name] += sum(values)

    require(
        rows == table["expected_rows"],
        f'Source row count mismatch: {table["table"]}',
    )

    return {
        "row_count": rows,
        "metrics": totals,
    }


def local_parquet_reader(release_dir):
    """Read files from a local release export directory."""

    root = Path(release_dir)

    def read_bytes(url):

        name, filename = url.rsplit("/", 2)[-2:]

        return (root / name / filename).read_bytes()

    return read_bytes


def decode_field(field):
    """Decode a Redshift Data API scalar."""

    require(
        isinstance(field, dict) and len(field) == 1,
        "Invalid result field",
    )

    if field.get("isNull") is True:

        return None

    if "longValue" in field and type(field["longValue"]) is int:

        return field["longValue"]

    if "stringValue" in field and isinstance(field["stringValue"], str):

        return field["stringValue"]

    raise ReconciliationFailed("Unsupported result field")


def fetch_rows(client, statement_id):
    """Read bounded, paginated Data API results."""

    rows = []

    token = None

    seen_tokens = set()

    for _ in range(20):

        params = {
            "Id": statement_id,
        }

        if token is not None:

            params["NextToken"] = token

        response = client.get_statement_result(**params)

        records = response.get("Records")

        require(
            isinstance(records, list),
            "Missing result records",
        )

        for record in records:

            require(
                isinstance(record, list),
                "Invalid result record",
            )

            rows.append([decode_field(field) for field in record])

        require(
            len(rows) <= 256,
            "Result exceeds reconciliation limit",
        )

        token = response.get("NextToken")

        if not token:

            total = response.get("TotalNumRows")

            if total is not None:

                require(
                    total == len(rows),
                    "Incomplete query result",
                )

            return rows

        require(
            isinstance(token, str) and token not in seen_tokens,
            "Invalid pagination token",
        )

        seen_tokens.add(token)

    raise ReconciliationFailed("Result pagination limit exceeded")


def normalize_type(
    data_type,
    char_length,
    precision,
    scale,
):

    require(
        isinstance(data_type, str),
        "Invalid catalog data type",
    )

    kind = data_type.strip().upper()

    if kind in {"NUMERIC", "DECIMAL"}:

        require(
            type(precision) is int and type(scale) is int,
            "Missing decimal precision or scale",
        )

        return f"DECIMAL({precision},{scale})"

    if kind in {"VARCHAR", "CHARACTER VARYING"}:

        require(
            type(char_length) is int,
            "Missing VARCHAR length",
        )

        return f"VARCHAR({char_length})"

    aliases = {
        "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
        "INT8": "BIGINT",
        "INT4": "INTEGER",
        "INT2": "SMALLINT",
        "FLOAT8": "DOUBLE PRECISION",
        "FLOAT4": "REAL",
        "BOOL": "BOOLEAN",
    }

    return aliases.get(kind, kind)


def validate_schema(table, rows):

    actual = []

    for position, row in enumerate(rows, start=1):

        require(
            len(row) == 6,
            "Invalid schema result",
        )

        (
            name,
            ordinal,
            data_type,
            char_length,
            precision,
            scale,
        ) = row

        require(
            ordinal == position,
            "Invalid column ordinal",
        )

        actual.append(
            {
                "name": name,
                "type": normalize_type(
                    data_type,
                    char_length,
                    precision,
                    scale,
                ),
            }
        )

    require(
        actual == table["columns"],
        f'Schema mismatch: {table["table"]}',
    )

    return actual


def build_schema_sql(table):

    staging = table["staging_table"]

    return (
        "SELECT c.column_name, c.ordinal_position, "
        "c.data_type, c.character_maximum_length, "
        "c.numeric_precision, c.numeric_scale "
        "FROM svv_columns AS c "
        "JOIN svv_tables AS t "
        "ON c.table_catalog = t.table_catalog "
        "AND c.table_schema = t.table_schema "
        "AND c.table_name = t.table_name "
        "WHERE c.table_catalog = current_database() "
        "AND c.table_schema = 'nyc_stage' "
        f"AND c.table_name = '{staging}' "
        "AND UPPER(t.table_type) = 'BASE TABLE' "
        "ORDER BY c.ordinal_position;"
    )


def build_metrics_sql(table):

    expressions = ["COUNT(*)"]

    for name in metric_names(table):

        expressions.extend(
            [
                f'COUNT("{name}")',
                (f'CAST(SUM(CAST("{name}" ' "AS DECIMAL(38,0))) AS VARCHAR(40))"),
            ]
        )

    target = f'nyc_stage."{table["staging_table"]}"'

    return "SELECT " + ", ".join(expressions) + f" FROM {target};"


def validate_metrics(table, expected, rows):

    metrics = metric_names(table)

    require(
        len(rows) == 1 and len(rows[0]) == 1 + 2 * len(metrics),
        "Invalid metrics result",
    )

    values = rows[0]

    actual_rows = values[0]

    require(
        type(actual_rows) is int and actual_rows == expected["row_count"],
        f'Row count mismatch: {table["table"]}',
    )

    actual = {}

    for index, name in enumerate(metrics):

        non_null = values[1 + 2 * index]

        raw_sum = values[2 + 2 * index]

        require(
            type(non_null) is int and non_null == actual_rows,
            f"NULL business metric: {name}",
        )

        require(
            isinstance(raw_sum, str),
            f"Invalid metric sum: {name}",
        )

        try:

            total = int(raw_sum)

        except ValueError as exc:

            raise ReconciliationFailed(f"Invalid metric sum: {name}") from exc

        require(
            total == expected["metrics"][name],
            f"Business metric mismatch: " f'{table["table"]}.{name}',
        )

        actual[name] = total

    return {
        "row_count": actual_rows,
        "metrics": actual,
    }


class DataReconciliationGate:

    def __init__(self, executor):

        self.executor = executor

        self.journal = executor.journal

    def _verify_load(self, operations):

        for key, sqls in operations:

            operation_id = self.executor.operation_id(key)

            record = self.journal.get(operation_id)

            require(
                record is not None
                and record["operation_key"] == key
                and record["sql_sha256"] == fingerprint(sqls)
                and record["state"] == "FINISHED"
                and bool(record["statement_id"]),
                f"Load evidence missing or incomplete: {key}",
            )

    def _query(self, key, sql):

        result = self.executor.execute(
            key,
            [sql],
            approved=True,
        )

        require(
            result["status"] == "FINISHED" and result["has_result_set"] is True,
            "Reconciliation query did not finish",
        )

        statement_id = result["statement_id"]

        rows = fetch_rows(
            self.executor.client,
            statement_id,
        )

        return rows, statement_id

    def run(
        self,
        plan_bytes,
        manifest_bytes,
        *,
        approved_plan_sha256,
        approved_manifest_sha256,
        bucket,
        release_id,
        read_bytes,
        approved=False,
    ):

        require(
            approved is True,
            "Explicit reconciliation approval required",
        )

        operations = build_operations(
            plan_bytes,
            manifest_bytes,
            approved_plan_sha256=approved_plan_sha256,
            approved_manifest_sha256=approved_manifest_sha256,
            bucket=bucket,
            release_id=release_id,
        )

        self._verify_load(operations)

        plan = json.loads(plan_bytes)

        source = {}

        # Verify all source evidence before remote queries.

        for table in plan["tables"]:

            source[table["table"]] = collect_source_metrics(
                table,
                read_bytes,
            )

        audit_id = uuid4().hex

        reports = {}

        for table in plan["tables"]:

            name = table["table"]

            prefix = f"{release_id}:reconcile:" f"{audit_id}:{name}"

            schema_rows, schema_id = self._query(
                f"{prefix}:schema",
                build_schema_sql(table),
            )

            actual_schema = validate_schema(
                table,
                schema_rows,
            )

            metric_rows, metrics_id = self._query(
                f"{prefix}:metrics",
                build_metrics_sql(table),
            )

            actual = validate_metrics(
                table,
                source[name],
                metric_rows,
            )

            reports[name] = {
                "staging_table": table["staging_table"],
                "schema": actual_schema,
                "expected": source[name],
                "actual": actual,
                "schema_statement_id": schema_id,
                "metrics_statement_id": metrics_id,
                "status": "PASS",
            }

        return {
            "schema_version": 1,
            "audit_id": audit_id,
            "gold_release_id": release_id,
            "plan_sha256": approved_plan_sha256,
            "manifest_sha256": approved_manifest_sha256,
            "workgroup_arn": self.executor.workgroup_arn,
            "database": self.executor.database,
            "namespace_arn": getattr(
                self.journal,
                "namespace_arn",
                None,
            ),
            "tables": reports,
            "status": "RECONCILED",
            "publication_allowed": False,
        }
