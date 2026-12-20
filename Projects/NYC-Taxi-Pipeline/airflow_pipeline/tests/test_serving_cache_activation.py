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

    assert pointer["activation_id"] == first["publication"]["activation_id"]

    assert pointer["gold_release_id"] == first["publication"]["gold_release_id"]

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

    assert a["release_metadata_sha256"] == b["release_metadata_sha256"]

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

    assert (root / "active.json").read_bytes() == before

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

    winners = [result for result in results if result is not None]

    assert len(winners) == 1
    assert activation._read_active(root) == winners[0]


def test_reserved_activation_guard(scenario):
    from scripts.refresh_delivery_reservation import (
        DeliveryReservation,
        read_reservation,
        reserve_locked,
    )

    root, first, second, competitor, _ = scenario
    before = activate(root, first)
    reserved = DeliveryReservation(
        "refresh-" + "a" * 64,
        second["publication"]["activation_id"],
        before["activation_id"],
    )
    with store._publish_lock(root):
        reserve_locked(root, reserved)

    # Even replay of the current pointer must respect the reservation.
    for inputs in (first, competitor):
        with pytest.raises(ValueError, match="matching delivery reservation"):
            activate(root, inputs, before["activation_id"])
    with pytest.raises(ValueError, match="Reserved activation identity mismatch"):
        activation.activate_certified_release(
            root,
            **competitor,
            expected_active=before["activation_id"],
            delivery_reservation=reserved,
        )
    assert activation._read_active(root) == before
    after = activation.activate_certified_release(
        root,
        **second,
        expected_active=before["activation_id"],
        delivery_reservation=reserved,
    )
    assert activation._read_active(root) == after
    assert read_reservation(root) == reserved


def test_full_predecessor_identity_required(scenario):
    from dataclasses import replace

    from scripts.refresh_delivery_reservation import read_reservation
    from scripts.refresh_remote_publisher import publish_remote_bound
    from scripts.refresh_state import DeliveryIdentity
    from scripts.serving_cache_contract import validate_certified_release

    root, first, second, _, _ = scenario
    before = activate(root, first)
    predecessor = DeliveryIdentity.from_active_pointer(before)
    expected = DeliveryIdentity.from_active_pointer(
        activation._pointer(validate_certified_release(**second))
    )
    stale = replace(predecessor, release_metadata_sha256="0" * 64)
    with pytest.raises(ValueError, match="Unexpected active cache identity"):
        publish_remote_bound(
            root,
            **second,
            candidate_id="refresh-" + "a" * 64,
            expected=expected,
            predecessor=stale,
        )
    assert activation._read_active(root) == before
    assert read_reservation(root) is None


@pytest.fixture
def delivery_case(tmp_path, monkeypatch, request):
    from functools import partial

    import test_redshift_reconciliation as reconciliation_tests
    from test_refresh_execution import reserve
    from test_refresh_state import candidate

    from scripts.refresh_execution import rolling_contract
    from scripts.refresh_remote_publisher import (
        acknowledge_remote,
        deliver_candidate,
        publish_remote_bound,
    )
    from scripts.refresh_state_store import RefreshStateStore
    from scripts.run_evidence import (
        start_run_evidence,
        record_refresh_lineage,
        finalize_run_evidence,
    )

    state_store = RefreshStateStore(tmp_path / "refresh")
    state_store.initialize()
    value = candidate(months=("2022-12", "2023-01", "2023-02", "2023-03"))
    pending = reserve(state_store, value=value, run_id="manual__delivery").pending
    binding = pending.execution

    # Use the real six-table certification fixture for this reserved run.
    monkeypatch.setattr(reconciliation_tests, "RELEASE", binding.gold_release_id)
    inputs, _ = request.getfixturevalue("cache_case")
    manifest = json.loads(inputs["manifest_bytes"])
    evidence_dir = tmp_path / "evidence"
    start_run_evidence(
        binding.run_id,
        rolling_contract(pending),
        dag_id=binding.dag_id,
        directory=evidence_dir,
    )
    record_refresh_lineage(
        binding.run_id,
        binding.dag_id,
        {
            "schema_version": 1,
            "candidate_id": pending.candidate_id,
            "raw_references": [
                ref.as_reader_reference() for ref in pending.raw_references
            ],
            "gold_release_id": manifest["gold_release_id"],
            "logical_window": manifest["logical_window"],
            "gold_delta_versions": manifest["gold_delta_versions"],
        },
        directory=evidence_dir,
    )
    finalize_run_evidence(
        binding.run_id,
        "SUCCEEDED",
        dag_id=binding.dag_id,
        directory=evidence_dir,
    )
    root = tmp_path / "cache"
    root.mkdir()
    publish = partial(publish_remote_bound, root)
    acknowledge = partial(acknowledge_remote, root)

    def run(**overrides):
        args = {
            **inputs,
            "candidate_id": pending.candidate_id,
            "evidence_directory": evidence_dir,
            "publish": publish,
            "acknowledge": acknowledge,
        }
        args.update(overrides)
        return deliver_candidate(state_store, **args)

    return root, state_store, inputs, publish, acknowledge, run


def test_delivery_commit_and_release(delivery_case):
    from scripts.refresh_delivery_reservation import read_reservation
    from scripts.refresh_state import DeliveryIdentity

    root, state_store, _, _, _, run = delivery_case
    result = run()
    assert state_store.load() == result
    assert result.pending is None
    assert result.committed.delivery == DeliveryIdentity.from_active_pointer(
        activation._read_active(root)
    )
    assert read_reservation(root) is None


def test_lost_publish_reply_retries_without_new_execution(delivery_case):
    from scripts.refresh_delivery_reservation import read_reservation

    root, state_store, inputs, publish, _, run = delivery_case

    def lost(*args, **kwargs):
        publish(*args, **kwargs)
        raise OSError("lost publish response")

    with pytest.raises(OSError, match="lost publish"):
        run(publish=lost)
    pending = state_store.load().pending
    assert pending.expected_delivery is not None
    assert state_store.load().committed is None
    assert read_reservation(root) is not None
    with pytest.raises(ValueError, match="matching delivery reservation"):
        activate(root, inputs)
    result = run()
    assert result.pending is None
    assert result.committed.execution == pending.execution
    assert result.committed.delivery == pending.expected_delivery
    assert read_reservation(root) is None


@pytest.mark.parametrize("release_first", [False, True])
def test_lost_acknowledgment_retries_only_ack(delivery_case, release_first):
    from scripts.refresh_delivery_reservation import read_reservation

    root, state_store, _, _, acknowledge, run = delivery_case

    def lost(committed):
        if release_first:
            acknowledge(committed)
        raise OSError("lost acknowledgment")

    with pytest.raises(OSError, match="lost acknowledgment"):
        run(acknowledge=lost)
    saved = state_store.load()
    assert saved.committed is not None and saved.pending is None
    assert (read_reservation(root) is None) == release_first

    def forbidden(*args, **kwargs):
        pytest.fail("Committed candidate must not publish again")

    assert (
        run(
            publish=forbidden,
            source_dir=None,
            manifest_bytes=None,
            publication=None,
            reconciliation=None,
        )
        == saved
    )
    assert state_store.load().revision == saved.revision
    assert read_reservation(root) is None


def test_manifest_lineage_mismatch_prevents_remote_publish(delivery_case):
    from scripts.refresh_delivery_reservation import read_reservation

    root, state_store, inputs, _, _, run = delivery_case
    manifest = json.loads(inputs["manifest_bytes"])
    first_table = next(iter(manifest["gold_delta_versions"]))
    manifest["gold_delta_versions"][first_table] += 1
    original = state_store.load()

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid lineage must not publish")

    with pytest.raises(ValueError, match="lineage mismatch"):
        run(manifest_bytes=json.dumps(manifest).encode(), publish=forbidden)
    assert state_store.load() == original
    assert activation._read_active(root) is None
    assert read_reservation(root) is None


def test_wrong_publish_response_does_not_commit(delivery_case):
    from dataclasses import replace

    root, state_store, _, publish, _, run = delivery_case

    def wrong(*args, **kwargs):
        actual = publish(*args, **kwargs)
        return replace(actual, plan_sha256="0" * 64)

    with pytest.raises(ValueError, match="readback mismatch"):
        run(publish=wrong)
    pending = state_store.load().pending
    assert pending.expected_delivery is not None
    assert state_store.load().committed is None
    # The correct response can be reconciled from the protected activation.
    assert run().committed.delivery == pending.expected_delivery


@pytest.mark.parametrize("lost_operation", ["publish", "acknowledge"])
def test_ssh_delivery_recovers_lost_response(
    delivery_case, tmp_path, monkeypatch, lost_operation
):
    import subprocess

    from scripts import refresh_ssh_transport as ssh
    from scripts.refresh_delivery_reservation import read_reservation
    from scripts.serving_snapshot_integrity import json_bytes

    root, state_store, _, _, _, run = delivery_case
    known = tmp_path / "known_hosts"
    key = tmp_path / "id_test"
    known.touch()
    key.touch()
    client = ssh.SSHTransport(
        host="cache.example.test",
        user="operator",
        known_hosts=known,
        identity_file=key,
        remote_project="/srv/nyc",
        remote_python="/srv/venv/bin/python",
        cache_root="/srv/cache",
        max_bytes=1024 * 1024 * 1024,
    )
    operations = []
    lost = False

    def loopback(command, *, stdin, stdout, timeout, check):
        nonlocal lost
        # The real receiver stages and certifies the six fixture Parquet
        # tables, but the SSH process is simulated without contacting a VPS.
        response = ssh.receive(stdin, root, max_bytes=client.max_bytes)
        operation = response["operation"]
        operations.append(operation)
        if operation == lost_operation and not lost:
            lost = True
            return subprocess.CompletedProcess(command, 255)
        stdout.write(json_bytes(response))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(ssh.subprocess, "run", loopback)
    with pytest.raises(ValueError, match="reconcile before retry"):
        run(publish=client.publish, acknowledge=client.acknowledge)
    interrupted = state_store.load()
    if lost_operation == "publish":
        assert interrupted.pending is not None
        assert interrupted.committed is None
        assert read_reservation(root) is not None
        result = run(publish=client.publish, acknowledge=client.acknowledge)
        assert operations == ["publish", "publish", "acknowledge"]
    else:
        assert interrupted.committed is not None and interrupted.pending is None
        assert read_reservation(root) is None
        result = run(
            publish=client.publish,
            acknowledge=client.acknowledge,
            source_dir=None,
            manifest_bytes=None,
            publication=None,
            reconciliation=None,
        )
        assert operations == ["publish", "acknowledge", "acknowledge"]
        assert result.revision == interrupted.revision
    assert result.pending is None
    assert result.committed is not None
    assert (
        activation._read_active(root) == result.committed.delivery.as_active_pointer()
    )
    assert read_reservation(root) is None
    assert not list((root / "staging").glob("ssh-*"))


def test_reserved_independent_warehouse_predecessors(scenario, publication_inputs):
    from scripts.refresh_remote_publisher import publish_remote_bound
    from scripts.refresh_delivery_reservation import (
        DeliveryReservation,
        read_reservation,
        reserve_locked,
    )
    from scripts.refresh_state import DeliveryIdentity
    from scripts.serving_cache_contract import validate_certified_release
    from dataclasses import replace

    root, first, _, _, _ = scenario
    params, _ = publication_inputs
    before = activate(root, first)
    second = successor(first, params, None, "3" * 32)
    assert second["publication"]["previous_active"] is None
    predecessor = DeliveryIdentity.from_active_pointer(before)
    expected = DeliveryIdentity.from_active_pointer(
        activation._pointer(validate_certified_release(**second))
    )
    candidate = "refresh-" + "a" * 64
    reservation = DeliveryReservation(
        candidate, expected.activation_id, predecessor.activation_id
    )
    with store._publish_lock(root):
        reserve_locked(root, reservation)
    with pytest.raises(ValueError, match="Pinned cache predecessor mismatch"):
        activation.activate_certified_release(
            root,
            **second,
            expected_active=predecessor.activation_id,
            delivery_reservation=reservation,
            cache_predecessor=replace(predecessor, release_metadata_sha256="0" * 64),
        )
    assert activation._read_active(root) == before
    for _ in range(2):
        assert (
            publish_remote_bound(
                root,
                **second,
                candidate_id=candidate,
                expected=expected,
                predecessor=predecessor,
            )
            == expected
        )
    assert activation._read_active(root) == expected.as_active_pointer()
    assert read_reservation(root) == reservation
