
"""Offline R5.2C activation, compare-and-swap and recovery tests."""

import json

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as store

from scripts.redshift_publication_coordinator import (
    active_identity,
    activation_request,
)

from scripts.redshift_publication_plan import (
    build_publication_plan,
)

from scripts.redshift_sql_executor import fingerprint


def successor(inputs, params, predecessor, audit_id):
    report = deepcopy(inputs["reconciliation"])
    report["audit_id"] = audit_id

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

    return {
        **inputs,
        "reconciliation": report,
        "publication": {
            **plan,
            "status": "PUBLISHED_VERIFIED",
            "previous_active": predecessor,
            "active_release": active_identity(plan),
            "sql_sha256": fingerprint(sqls),
        },
    }


@pytest.fixture
def scenario(
    tmp_path,
    cache_case,
    publication_inputs,
):
    first, client = cache_case
    params, _ = publication_inputs

    predecessor = first["publication"]["active_release"]

    second = successor(
        first,
        params,
        predecessor,
        "1" * 32,
    )

    competitor = successor(
        first,
        params,
        predecessor,
        "2" * 32,
    )

    return (
        tmp_path / "cache",
        first,
        second,
        competitor,
        client,
    )


def activate(root, inputs, expected=None):
    return activation.activate_certified_release(
        root,
        **inputs,
        expected_active=expected,
    )


def test_activate_and_replay(
    scenario,
    monkeypatch,
):
    root, first, _, _, client = scenario

    before = len(client.submissions)

    pointer = activate(root, first)

    assert activation._read_active(root) == pointer

    assert (
        pointer["activation_id"]
        == first["publication"]["activation_id"]
    )

    assert (
        pointer["gold_release_id"]
        == first["publication"]["gold_release_id"]
    )

    def unexpected_write(*args):
        pytest.fail("Replay must not rewrite active.json")

    monkeypatch.setattr(
        activation,
        "_write_active",
        unexpected_write,
    )

    assert activate(root, first) == pointer
    assert len(client.submissions) == before


def test_sequential_activation_reuses_release(scenario):
    root, first, second, _, _ = scenario

    a = activate(root, first)

    b = activate(
        root,
        second,
        a["activation_id"],
    )

    assert a["activation_id"] != b["activation_id"]
    assert a["gold_release_id"] == b["gold_release_id"]

    assert (
        a["release_metadata_sha256"]
        == b["release_metadata_sha256"]
    )

    assert len(list((root / "releases").iterdir())) == 1
    assert activation._read_active(root) == b


def test_stale_writer_rejected(scenario):
    root, first, second, _, _ = scenario

    a = activate(root, first)

    with pytest.raises(
        ValueError,
        match="Stale expected active",
    ):
        activate(root, second)

    assert activation._read_active(root) == a


def test_stale_certified_predecessor_rejected(scenario):
    root, first, second, _, _ = scenario

    a = activate(root, first)

    b = activate(
        root,
        second,
        a["activation_id"],
    )

    with pytest.raises(
        ValueError,
        match="Certified predecessor",
    ):
        activate(
            root,
            first,
            b["activation_id"],
        )

    assert activation._read_active(root) == b


def test_replace_failure_preserves_active(
    scenario,
    monkeypatch,
):
    root, first, second, _, _ = scenario

    a = activate(root, first)

    before = (root / "active.json").read_bytes()

    def fail(*args):
        raise OSError("interrupted replacement")

    with monkeypatch.context() as context:
        context.setattr(
            activation.os,
            "replace",
            fail,
        )

        with pytest.raises(
            OSError,
            match="interrupted",
        ):
            activate(
                root,
                second,
                a["activation_id"],
            )

    assert (
        (root / "active.json").read_bytes()
        == before
    )

    assert not list(root.glob(".active-*.tmp"))

    b = activate(
        root,
        second,
        a["activation_id"],
    )

    assert activation._read_active(root) == b


def test_invalid_certification_preserves_active(scenario):
    root, first, second, _, _ = scenario

    a = activate(root, first)

    second["publication"]["status"] = "FAILED"

    with pytest.raises(ValueError):
        activate(
            root,
            second,
            a["activation_id"],
        )

    assert activation._read_active(root) == a


@pytest.mark.parametrize(
    "damage",
    [
        "json",
        "metadata_digest",
        "release_path",
    ],
)
def test_invalid_pointer_fails_closed(
    scenario,
    damage,
):
    root, first, second, _, _ = scenario

    a = activate(root, first)

    path = root / "active.json"

    if damage == "json":
        path.write_text(
            "{",
            encoding="utf-8",
        )

    else:
        invalid = dict(a)

        if damage == "metadata_digest":
            invalid["release_metadata_sha256"] = "0" * 64
        else:
            invalid["gold_release_id"] = "../outside"

        path.write_text(
            json.dumps(invalid),
            encoding="utf-8",
        )

    before = path.read_bytes()

    with pytest.raises(ValueError):
        activate(
            root,
            second,
            a["activation_id"],
        )

    assert path.read_bytes() == before


def test_concurrent_competing_writers(scenario):
    root, first, second, competitor, _ = scenario

    a = activate(root, first)

    def attempt(inputs):
        try:
            return activate(
                root,
                inputs,
                a["activation_id"],
            )

        except ValueError as exc:
            assert "Stale expected active" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                attempt,
                [second, competitor],
            )
        )

    winners = [
        result
        for result in results
        if result is not None
    ]

    assert len(winners) == 1
    assert activation._read_active(root) == winners[0]
