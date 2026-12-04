"""R4.4E: build a reviewable database bootstrap plan."""

from scripts.redshift_sql_executor import WORKGROUP_ARN

RUNTIME_USER = "IAMR:NYCV2RuntimeRole"
COPY_ROLE_NAME = "nyc-v2-redshift-copy"
DATABASE = "nyc_v2"


def build_bootstrap_plan(deployment):
    """Generate SQL without connecting to AWS."""

    workgroup_arn = deployment.get("workgroup_arn")
    database = deployment.get("database")
    copy_role_arn = deployment.get("copy_role_arn")

    if not isinstance(workgroup_arn, str) or not WORKGROUP_ARN.fullmatch(workgroup_arn):
        raise ValueError("Invalid workgroup ARN")

    if database != DATABASE:
        raise ValueError("Unexpected database")

    account_id = workgroup_arn.split(":")[4]

    expected_role_arn = f"arn:aws:iam::{account_id}:role/{COPY_ROLE_NAME}"

    if copy_role_arn != expected_role_arn:
        raise ValueError("Unexpected COPY role ARN")

    identity_sql = "SELECT current_user, current_database();"

    grant_sqls = [
        f'GRANT CREATE ON DATABASE "{database}" ' f'TO "{RUNTIME_USER}";',
        "REVOKE ASSUMEROLE ON ALL FROM PUBLIC FOR ALL;",
        "GRANT ASSUMEROLE ON default " f'TO "{RUNTIME_USER}" FOR COPY;',
        f"GRANT ASSUMEROLE ON '{copy_role_arn}' " f'TO "{RUNTIME_USER}" FOR COPY;',
    ]

    verification_sql = (
        "SELECT has_assumerole_privilege("
        f"'{RUNTIME_USER}', "
        f"'{copy_role_arn}', "
        "'COPY'"
        ");"
    )

    return {
        "schema_version": 1,
        "workgroup_arn": workgroup_arn,
        "database": database,
        "copy_role_arn": copy_role_arn,
        "runtime_user": RUNTIME_USER,
        "identity_sql": identity_sql,
        "grant_sqls": grant_sqls,
        "verification_sql": verification_sql,
        "expected_verification": True,
        "auto_execute": False,
    }
