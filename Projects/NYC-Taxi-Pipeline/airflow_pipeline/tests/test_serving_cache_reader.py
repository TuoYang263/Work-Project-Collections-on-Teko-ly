"""R5.3A: offline release-pinning tests."""

import hashlib
import json
import shutil

import pytest

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case
from test_serving_cache_activation import scenario, activate

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as store
from scripts.serving_cache_reader import pin_active_release
from scripts.serving_snapshot_integrity import TABLES, json_bytes


def test_pin_verified_release(scenario):
    root, first, _, _, client = scenario

    pointer = activate(root, first)

    before = len(client.submissions)
    active_bytes = (root / "active.json").read_bytes()

    pinned = pin_active_release(root)

    assert pinned.identity == pointer

    for name in TABLES:
        assert pinned.table_metadata(name)["row_count"] == 3

        assert all(
            path.is_file()
            for path in pinned.parquet_files(name)
        )

        assert all(
            path.parent == pinned.directory / name
            for path in pinned.parquet_files(name)
        )

    assert (root / "active.json").read_bytes() == active_bytes
    assert len(client.submissions) == before


def test_same_release_new_activation(scenario):
    root, first, second, _, _ = scenario

    a = activate(root, first)
    old = pin_active_release(root)

    b = activate(root, second, a["activation_id"])
    new = pin_active_release(root)

    assert old.identity == a
    assert new.identity == b

    assert old.directory == new.directory

    assert (
        old.identity["activation_id"]
        != new.identity["activation_id"]
    )


def test_physical_release_switch(scenario, monkeypatch):
    root, first, _, _, _ = scenario

    a = activate(root, first)
    old = pin_active_release(root)

    # Synthetic second physical release, for reader isolation only.
    # R5.2C covers the real certification and CAS writer.

    b = dict(
        a,
        gold_release_id="reader-test-b",
        activation_id="b" * 64,
    )

    target = root / "releases" / b["gold_release_id"]

    shutil.copytree(old.directory, target)

    metadata_path = target / store.METADATA_NAME

    metadata = json.loads(metadata_path.read_bytes())

    metadata["gold_release_id"] = b["gold_release_id"]

    raw = json_bytes(metadata)

    metadata_path.write_bytes(raw)

    b["release_metadata_sha256"] = (
        hashlib.sha256(raw).hexdigest()
    )

    # Simulate activation changing immediately
    # after the reader captured A.

    read_active = activation._read_active

    def switch_after_read(cache_root):
        pointer = read_active(cache_root)

        activation._write_active(cache_root, b)

        return pointer

    with monkeypatch.context() as context:
        context.setattr(
            activation,
            "_read_active",
            switch_after_read,
        )

        during = pin_active_release(root)

    new = pin_active_release(root)

    assert during.identity == old.identity == a

    assert new.identity == b

    for name in TABLES:
        assert (
            during.parquet_files(name)
            == old.parquet_files(name)
        )

        assert (
            new.parquet_files(name)
            != old.parquet_files(name)
        )


def test_caller_cannot_mutate_pin(scenario):
    root, first, _, _, _ = scenario

    a = activate(root, first)

    pinned = pin_active_release(root)

    pinned.identity["gold_release_id"] = "wrong"

    pinned.table_metadata(TABLES[0])["files"].clear()

    assert pinned.identity == a

    assert pinned.parquet_files(TABLES[0])

    with pytest.raises(
        ValueError,
        match="Unknown serving table",
    ):
        pinned.parquet_files("../outside")


def test_no_active_release(tmp_path):
    with pytest.raises(
        ValueError,
        match="No active certified release",
    ):
        pin_active_release(tmp_path)


@pytest.mark.parametrize(
    "damage",
    ["pointer", "metadata", "parquet"],
)
def test_corruption_rejected(scenario, damage):
    root, first, _, _, _ = scenario

    activate(root, first)

    pinned = pin_active_release(root)

    paths = {
        "pointer": root / "active.json",
        "metadata": pinned.directory / store.METADATA_NAME,
        "parquet": pinned.parquet_files(TABLES[0])[0],
    }

    paths[damage].write_bytes(b"corrupt")

    with pytest.raises(ValueError):
        pin_active_release(root)
