"""R5.3B: offline DuckDB serving-session tests."""

import hashlib
import json
import shutil

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case
from test_serving_cache_activation import scenario, activate

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as store
from scripts.serving_cache_duckdb import open_serving_session

from scripts.serving_snapshot_integrity import (
    TABLES,
    json_bytes,
    scan_parts,
)


def test_queries_all_six_tables(scenario):

    root, first, _, _, client = scenario

    pointer = activate(root, first)

    before = len(client.submissions)

    active_bytes = (
        root / "active.json"
    ).read_bytes()

    with open_serving_session(root) as (pinned, connection):

        assert pinned.identity == pointer

        for name in TABLES:

            count = connection.execute(
                f'SELECT COUNT(*) FROM "{name}"'
            ).fetchone()[0]

            assert (
                count
                == pinned.table_metadata(name)["row_count"]
                == 3
            )

        # Query actual Parquet values, not just row-count metadata.
        name = TABLES[0]

        metric = pinned.table_metadata(name)["columns"][1]["name"]

        result = connection.execute(
            f'SELECT SUM("{metric}") FROM "{name}"'
        ).fetchone()[0]

        assert result == 30

    assert (
        root / "active.json"
    ).read_bytes() == active_bytes

    assert len(client.submissions) == before


def test_physical_release_switch(scenario):

    root, first, _, _, _ = scenario

    a = activate(root, first)

    with open_serving_session(root) as (old, old_connection):

        name = TABLES[0]

        metric = old.table_metadata(name)["columns"][1]["name"]

        sql = f'SELECT SUM("{metric}") FROM "{name}"'

        assert old_connection.execute(sql).fetchone()[0] == 30

        # Synthetic second release with different values.
        # Used only to test reader isolation.

        b = dict(
            a,
            gold_release_id="duckdb-test-b",
            activation_id="b" * 64,
        )

        target = root / "releases" / b["gold_release_id"]

        shutil.copytree(old.directory, target)

        metadata_path = target / store.METADATA_NAME

        metadata = json.loads(
            metadata_path.read_bytes()
        )

        metadata["gold_release_id"] = b["gold_release_id"]

        path = target / name / old.parquet_files(name)[0].name

        table = pq.read_table(path)

        index = table.schema.get_field_index(metric)

        changed = table.set_column(
            index,
            metric,
            pa.array([50, 100, 150]),
        )

        pq.write_table(changed, path)

        metadata["tables"][name]["files"] = scan_parts(
            target,
            name,
        )

        raw = json_bytes(metadata)

        metadata_path.write_bytes(raw)

        b["release_metadata_sha256"] = (
            hashlib.sha256(raw).hexdigest()
        )

        activation._write_active(root, b)

        with open_serving_session(root) as (new, new_connection):

            assert old.identity == a
            assert new.identity == b

            assert (
                old_connection.execute(sql).fetchone()[0]
                == 30
            )

            assert (
                new_connection.execute(sql).fetchone()[0]
                == 300
            )


def test_external_file_rejected(scenario, tmp_path):

    root, first, _, _, _ = scenario

    activate(root, first)

    outside = tmp_path / "outside.csv"

    outside.write_text("value\n123\n")

    with open_serving_session(root) as (_, connection):

        with pytest.raises(duckdb.PermissionException):

            connection.execute(
                "SELECT * FROM read_csv_auto(?)",
                [str(outside)],
            )


def test_closed_after_exception(scenario):

    root, first, _, _, _ = scenario

    activate(root, first)

    with pytest.raises(RuntimeError, match="test failure"):

        with open_serving_session(root) as (_, connection):

            raise RuntimeError("test failure")

    with pytest.raises(duckdb.ConnectionException):

        connection.execute("SELECT 1")


def test_no_active_release(tmp_path):

    with pytest.raises(
        ValueError,
        match="No active certified release",
    ):

        with open_serving_session(tmp_path):

            pytest.fail(
                "Must not open an uncertified session"
            )


def test_corrupt_release_rejected(scenario):

    root, first, _, _, _ = scenario

    pointer = activate(root, first)

    directory = (
        root
        / "releases"
        / pointer["gold_release_id"]
        / TABLES[0]
    )

    next(
        directory.glob("*.parquet")
    ).write_bytes(b"corrupt")

    with pytest.raises(ValueError):

        with open_serving_session(root):

            pytest.fail(
                "Must not open a corrupt session"
            )
