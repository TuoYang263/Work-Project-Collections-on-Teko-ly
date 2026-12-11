"""R5.3B: local DuckDB sessions over one certified cache activation."""

from contextlib import contextmanager
from pathlib import Path

import duckdb

from scripts.serving_cache_reader import pin_active_release
from scripts.serving_snapshot_integrity import TABLES


@contextmanager
def open_serving_session(cache_root: Path):
    """Yield the pinned release and a private, trusted-SQL connection.

    Callers must use fixed, application-owned SQL, not arbitrary user SQL.
    Views refer to immutable Parquet files; releases must remain available
    for the lifetime of the session.
    """
    pinned = pin_active_release(cache_root)

    inventory = {
        name: [
            str(path)
            for path in pinned.parquet_files(name)
        ]
        for name in TABLES
    }

    allowed_paths = [
        path
        for files in inventory.values()
        for path in files
    ]

    if any(
        char in path
        for path in allowed_paths
        for char in "*?[]"
    ):
        raise ValueError(
            "Glob characters are not allowed in cache paths"
        )

    connection = duckdb.connect(
        database=":memory:",
        config={
            "threads": "2",
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
        },
    )

    try:
        connection.execute(
            "SET allowed_paths = ?",
            [allowed_paths],
        )

        connection.execute(
            "SET enable_external_access = false"
        )

        connection.execute(
            "SET lock_configuration = true"
        )

        for name in TABLES:

            relation = connection.read_parquet(
                inventory[name],
                hive_partitioning=False,
            )

            expected_columns = [
                column["name"]
                for column in
                pinned.table_metadata(name)["columns"]
            ]

            if relation.columns != expected_columns:
                raise ValueError(
                    f"DuckDB column mismatch: {name}"
                )

            relation.create_view(
                name,
                replace=False,
            )

        yield pinned, connection

    finally:
        connection.close()
