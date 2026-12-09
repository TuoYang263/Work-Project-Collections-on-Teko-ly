
"""Offline R5.2B release storage tests; independent of activation."""

import json

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case

from scripts import serving_cache_store as store

from scripts.redshift_publication_coordinator import (
    active_identity,
    activation_request,
)

from scripts.redshift_publication_plan import (
    build_publication_plan,
)

from scripts.redshift_sql_executor import fingerprint

from scripts.serving_snapshot_integrity import (
    TABLES,
    scan_parts,
)


def test_store_and_replay(
    tmp_path,
    cache_case,
    monkeypatch,
):
    inputs, client = cache_case

    root = tmp_path / "cache"
    root.mkdir()

    pointer = root / "active.json"
    pointer.write_bytes(b"existing pointer")

    before = len(client.submissions)

    contract = store.store_certified_release(
        root,
        **inputs,
    )

    target = root / "releases" / contract["gold_release_id"]

    metadata = json.loads(
        (target / store.METADATA_NAME).read_bytes()
    )

    assert metadata == {
        key: contract[key]
        for key in store.RELEASE_FIELDS
    }

    for name in TABLES:
        assert (
            scan_parts(target, name)
            == metadata["tables"][name]["files"]
        )

    def unexpected_copy(*args):
        pytest.fail("Idempotent replay must not copy")

    monkeypatch.setattr(
        store,
        "_copy_part",
        unexpected_copy,
    )

    assert (
        store.store_certified_release(root, **inputs)
        == contract
    )

    assert pointer.read_bytes() == b"existing pointer"
    assert not list((root / "staging").iterdir())
    assert len(client.submissions) == before


def test_new_activation_reuses_release(
    tmp_path,
    cache_case,
    publication_inputs,
    monkeypatch,
):
    inputs, _ = cache_case
    params, _ = publication_inputs

    root = tmp_path / "cache"

    first = store.store_certified_release(
        root,
        **inputs,
    )

    predecessor = inputs["publication"]["active_release"]

    report = deepcopy(inputs["reconciliation"])
    report["audit_id"] = "1" * 32

    plan = build_publication_plan(
        **{
            **params,
            "reconciliation": report,
        },
        expected_active=predecessor,
    )

    _, sqls = activation_request(
        plan,
        predecessor,
    )

    publication = {
        **plan,
        "status": "PUBLISHED_VERIFIED",
        "previous_active": predecessor,
        "active_release": active_identity(plan),
        "sql_sha256": fingerprint(sqls),
    }

    def unexpected_copy(*args):
        pytest.fail("Same release must reuse stored bytes")

    monkeypatch.setattr(
        store,
        "_copy_part",
        unexpected_copy,
    )

    second = store.store_certified_release(
        root,
        **{
            **inputs,
            "publication": publication,
            "reconciliation": report,
        },
    )

    assert second["activation_id"] != first["activation_id"]
    assert second["gold_release_id"] == first["gold_release_id"]

    assert len(list((root / "releases").iterdir())) == 1
    assert not (root / "active.json").exists()


@pytest.mark.parametrize(
    "failure",
    ["error", "corrupt"],
)
def test_failed_copy_is_not_published(
    tmp_path,
    cache_case,
    monkeypatch,
    failure,
):
    inputs, _ = cache_case
    root = tmp_path / "cache"

    def bad_copy(source, destination):
        destination.write_bytes(b"partial")

        if failure == "error":
            raise OSError("copy interrupted")

    monkeypatch.setattr(
        store,
        "_copy_part",
        bad_copy,
    )

    with pytest.raises(
        OSError if failure == "error" else ValueError
    ):
        store.store_certified_release(
            root,
            **inputs,
        )

    assert not list((root / "releases").iterdir())
    assert not list((root / "staging").iterdir())
    assert not (root / "active.json").exists()


@pytest.mark.parametrize(
    "damage",
    ["metadata", "part"],
)
def test_existing_corrupt_release_is_not_overwritten(
    tmp_path,
    cache_case,
    damage,
):
    inputs, _ = cache_case
    root = tmp_path / "cache"

    contract = store.store_certified_release(
        root,
        **inputs,
    )

    target = root / "releases" / contract["gold_release_id"]

    file = (
        target / store.METADATA_NAME
        if damage == "metadata"
        else next(
            (target / TABLES[0]).glob("*.parquet")
        )
    )

    file.write_bytes(b"tampered")

    with pytest.raises(ValueError):
        store.store_certified_release(
            root,
            **inputs,
        )

    assert file.read_bytes() == b"tampered"


def test_invalid_certification_does_not_create_cache(
    tmp_path,
    cache_case,
):
    inputs, _ = cache_case
    root = tmp_path / "cache"

    inputs["publication"]["status"] = "FAILED"

    with pytest.raises(ValueError):
        store.store_certified_release(
            root,
            **inputs,
        )

    assert not root.exists()


def test_concurrent_same_release(
    tmp_path,
    cache_case,
):
    inputs, _ = cache_case
    root = tmp_path / "cache"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: store.store_certified_release(
                    root,
                    **inputs,
                ),
                range(2),
            )
        )

    assert results[0] == results[1]
    assert len(list((root / "releases").iterdir())) == 1
    assert not list((root / "staging").iterdir())
