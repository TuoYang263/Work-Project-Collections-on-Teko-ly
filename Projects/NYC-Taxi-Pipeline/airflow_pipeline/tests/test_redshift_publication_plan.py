"""Offline publication plan contract tests."""

import json

import pytest

from test_redshift_reconciliation import environment

from scripts.redshift_publication_plan import (
    build_publication_plan,
)

from scripts.redshift_sql_executor import fingerprint

NAMESPACE = (
    "arn:aws:redshift-serverless:eu-central-1:"
    "123456789012:namespace/"
    "87654321-4321-4321-4321-210987654321"
)


@pytest.fixture
def publication_inputs(environment):

    gate, client, inputs, _ = environment

    # Synthetic namespace identity for the local test fixture.

    gate.journal.namespace_arn = NAMESPACE

    report = gate.run(
        **inputs,
        approved=True,
    )

    params = {key: value for key, value in inputs.items() if key != "read_bytes"}

    params["reconciliation"] = report

    params["deployment"] = {
        "workgroup_arn": gate.executor.workgroup_arn,
        "namespace_arn": NAMESPACE,
        "database": gate.executor.database,
    }

    return params, client


def test_valid_publication_plan(publication_inputs):

    params, client = publication_inputs

    before = len(client.submissions)

    result = build_publication_plan(**params)

    assert result["status"] == "PLANNED"
    assert result["execution_mode"] == "TRANSACTION"
    assert result["publication_allowed"] is False
    assert result["auto_execute"] is False

    assert len(result["sqls"]) == 8

    assert result["sql_sha256"] == fingerprint(result["sqls"])

    assert len(client.submissions) == before


def test_all_views_reference_release_tables(
    publication_inputs,
):

    params, _ = publication_inputs

    result = build_publication_plan(**params)

    copy_plan = json.loads(params["plan_bytes"])

    for sql, table in zip(
        result["sqls"][1:7],
        copy_plan["tables"],
    ):

        name = table["table"]

        staging = table["staging_table"]

        assert sql.startswith(f'CREATE OR REPLACE VIEW nyc_serving."{name}"')

        assert sql.endswith(f'FROM nyc_stage."{staging}";')

        assert "SELECT *" not in sql


def test_active_release_metadata(publication_inputs):

    params, _ = publication_inputs

    result = build_publication_plan(**params)

    sql = result["sqls"][-1]

    assert "nyc_serving.active_release" in sql

    assert params["release_id"] in sql

    assert params["approved_plan_sha256"] in sql

    assert params["approved_manifest_sha256"] in sql

    assert params["reconciliation"]["audit_id"] in sql


def test_deterministic_plan(publication_inputs):

    params, _ = publication_inputs

    assert build_publication_plan(**params) == build_publication_plan(**params)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "FAILED"),
        ("publication_allowed", True),
        ("schema_version", 2),
        ("audit_id", "invalid"),
        ("gold_release_id", "other-release"),
        ("plan_sha256", "0" * 64),
        ("manifest_sha256", "0" * 64),
        ("workgroup_arn", "other-workgroup"),
        ("namespace_arn", None),
        ("database", "other-database"),
    ],
)
def test_invalid_reconciliation_rejected(
    publication_inputs,
    field,
    value,
):

    params, client = publication_inputs

    before = len(client.submissions)

    params["reconciliation"][field] = value

    with pytest.raises(ValueError):

        build_publication_plan(**params)

    assert len(client.submissions) == before


def test_missing_table_rejected(publication_inputs):

    params, _ = publication_inputs

    tables = params["reconciliation"]["tables"]

    tables.pop(next(iter(tables)))

    with pytest.raises(
        ValueError,
        match="inventory mismatch",
    ):

        build_publication_plan(**params)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "FAIL"),
        ("schema", []),
        ("staging_table", "wrong_table"),
        ("metrics_statement_id", None),
    ],
)
def test_invalid_table_evidence(
    publication_inputs,
    field,
    value,
):

    params, _ = publication_inputs

    tables = params["reconciliation"]["tables"]

    evidence = next(iter(tables.values()))

    evidence[field] = value

    with pytest.raises(ValueError):

        build_publication_plan(**params)


def test_row_count_mismatch(publication_inputs):

    params, _ = publication_inputs

    evidence = next(iter(params["reconciliation"]["tables"].values()))

    evidence["actual"]["row_count"] += 1

    with pytest.raises(
        ValueError,
        match="Row count mismatch",
    ):

        build_publication_plan(**params)


def test_business_metric_mismatch(publication_inputs):

    params, _ = publication_inputs

    evidence = next(iter(params["reconciliation"]["tables"].values()))

    metrics = evidence["actual"]["metrics"]

    metrics[next(iter(metrics))] += 1

    with pytest.raises(
        ValueError,
        match="Business metric mismatch",
    ):

        build_publication_plan(**params)


def test_duplicate_statement_evidence(
    publication_inputs,
):

    params, _ = publication_inputs

    evidence = next(iter(params["reconciliation"]["tables"].values()))

    evidence["metrics_statement_id"] = evidence["schema_statement_id"]

    with pytest.raises(
        ValueError,
        match="statement evidence",
    ):

        build_publication_plan(**params)


def test_cross_account_deployment(
    publication_inputs,
):

    params, _ = publication_inputs

    params["deployment"]["namespace_arn"] = NAMESPACE.replace(
        "123456789012",
        "999999999999",
    )

    with pytest.raises(
        ValueError,
        match="account mismatch",
    ):

        build_publication_plan(**params)
