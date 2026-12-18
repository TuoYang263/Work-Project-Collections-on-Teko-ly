from unittest.mock import Mock

import pytest

from scripts import revision_aware_s3_ingestion as mod
from tests.test_revision_aware_s3_ingestion import setup


def test_default_prefix(setup):
    staged, _, client, _, _ = setup

    result = mod.ingest_revision(
        client, "bucket", staged
    )

    assert result["raw_key"].startswith(
        "raw/nyc_tlc/yellow/revisions/"
    )


def test_isolated_prefix(setup):
    staged, _, client, _, publish = setup

    prefix = "tmp/integration/r61d/" + "a" * 32

    result = mod.ingest_revision(
        client,
        "bucket",
        staged,
        prefix=prefix,
    )

    assert result["raw_key"].startswith(prefix + "/")

    assert result["manifest_key"].startswith(
        prefix + "/"
    )

    assert publish.call_args.args[2] == result["manifest_key"]


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "raw",
        "raw/nyc_tlc/yellow",
        "tmp",
        "tmp/integration/r61d",
        "tmp/integration/r61d/invalid",
        "tmp/integration/r61d/../raw",
        "bronze/nyc_tlc/yellow",
    ],
)
def test_invalid_prefix(prefix):
    client = Mock()

    with pytest.raises(
        ValueError,
        match="Invalid ingestion prefix",
    ):
        mod.ingest_revision(
            client,
            "bucket",
            Mock(),
            prefix=prefix,
        )

    assert not client.mock_calls
