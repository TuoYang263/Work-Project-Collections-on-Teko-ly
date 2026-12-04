import pytest

from scripts.redshift_bootstrap_plan import (
    build_bootstrap_plan,
)


@pytest.fixture
def deployment():
    return {
        "workgroup_arn": (
            "arn:aws:redshift-serverless:"
            "eu-central-1:123456789012:"
            "workgroup/11111111-2222-3333-4444-555555555555"
        ),
        "database": "nyc_v2",
        "copy_role_arn": ("arn:aws:iam::123456789012:" "role/nyc-v2-redshift-copy"),
    }


def test_valid_bootstrap_plan(deployment):

    plan = build_bootstrap_plan(deployment)

    assert plan["schema_version"] == 1
    assert plan["workgroup_arn"] == deployment["workgroup_arn"]
    assert plan["database"] == "nyc_v2"
    assert plan["copy_role_arn"] == deployment["copy_role_arn"]
    assert plan["runtime_user"] == "IAMR:NYCV2RuntimeRole"
    assert plan["auto_execute"] is False
    assert plan["expected_verification"] is True


def test_grant_sequence(deployment):

    plan = build_bootstrap_plan(deployment)

    assert plan["grant_sqls"] == [
        'GRANT CREATE ON DATABASE "nyc_v2" ' 'TO "IAMR:NYCV2RuntimeRole";',
        "REVOKE ASSUMEROLE ON ALL FROM PUBLIC FOR ALL;",
        "GRANT ASSUMEROLE ON default " 'TO "IAMR:NYCV2RuntimeRole" FOR COPY;',
        "GRANT ASSUMEROLE ON "
        "'arn:aws:iam::123456789012:role/nyc-v2-redshift-copy' "
        'TO "IAMR:NYCV2RuntimeRole" FOR COPY;',
    ]


def test_verification_sql(deployment):

    plan = build_bootstrap_plan(deployment)

    assert plan["identity_sql"] == ("SELECT current_user, current_database();")

    assert plan["verification_sql"] == (
        "SELECT has_assumerole_privilege("
        "'IAMR:NYCV2RuntimeRole', "
        "'arn:aws:iam::123456789012:role/nyc-v2-redshift-copy', "
        "'COPY');"
    )


def test_deterministic_plan(deployment):

    assert build_bootstrap_plan(deployment) == build_bootstrap_plan(deployment)


@pytest.mark.parametrize(
    "field,value",
    [
        ("workgroup_arn", None),
        ("workgroup_arn", "invalid"),
        ("database", "production"),
        ("database", 'nyc_v2"; DROP DATABASE test;'),
        (
            "copy_role_arn",
            "arn:aws:iam::999999999999:role/nyc-v2-redshift-copy",
        ),
        (
            "copy_role_arn",
            "arn:aws:iam::123456789012:role/AdminRole",
        ),
        ("copy_role_arn", None),
    ],
)
def test_invalid_deployment_rejected(
    deployment,
    field,
    value,
):

    deployment[field] = value

    with pytest.raises(ValueError):
        build_bootstrap_plan(deployment)


@pytest.mark.parametrize(
    "field",
    [
        "workgroup_arn",
        "database",
        "copy_role_arn",
    ],
)
def test_missing_deployment_field(
    deployment,
    field,
):

    del deployment[field]

    with pytest.raises(ValueError):
        build_bootstrap_plan(deployment)
