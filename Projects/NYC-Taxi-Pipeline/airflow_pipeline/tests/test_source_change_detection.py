from dataclasses import replace

import pytest

from scripts.source_discovery import DiscoveryResult, SourceMetadata
from scripts.source_change_detection import (
    ChangeDetectionError, ChangeStatus, CommittedSource, CommittedSourceState,
    VerifiedSource, compare_source_metadata, resolve_content_verification,
    compare_content,
)

A, B = 'a' * 64, 'b' * 64


def window(months=('2026-07', '2026-08', '2026-09', '2026-10')):
    return DiscoveryResult(months[1:], months[0], tuple(
        SourceMetadata(m, f'https://example.com/{m}', 'etag', 'date', 100)
        for m in months))


def committed(w):
    return CommittedSourceState(w.logical_months, w.boundary_month,
                                tuple(CommittedSource(s, A) for s in w.sources))


def evidence(plan, digest=A):
    pending = {c.data_month for c in plan.changes if c.status in
               {ChangeStatus.NEW_SOURCE, ChangeStatus.VERIFY_CONTENT}}
    return {s.data_month: VerifiedSource(s, digest) for s in plan.observed.sources
            if s.data_month in pending}


def test_initial():
    plan = compare_source_metadata(window(), None)
    assert plan.initial_load and not plan.window_advanced
    with pytest.raises(ChangeDetectionError):
        _ = plan.requires_refresh
    result = resolve_content_verification(plan, evidence(plan))
    assert result.requires_refresh
    assert all(c.status == ChangeStatus.NEW_SOURCE_VERIFIED for c in result.changes)
    assert len(result.verified_sources) == 4


def test_no_change():
    w = window()
    plan = compare_source_metadata(w, committed(w))
    assert not plan.requires_refresh
    assert not plan.requires_content_verification
    assert all(c.status == ChangeStatus.UNCHANGED_METADATA for c in plan.changes)


@pytest.mark.parametrize('months', [('2026-08','2026-09','2026-10','2026-11'),
                                    ('2026-11','2026-12','2027-01','2027-02')])
def test_advance(months):
    plan = compare_source_metadata(window(months), committed(window()))
    assert plan.window_advanced
    result = resolve_content_verification(plan, evidence(plan))
    assert result.requires_refresh
    assert result.changes[-1].status == ChangeStatus.NEW_SOURCE_VERIFIED


@pytest.mark.parametrize('index', range(4))
@pytest.mark.parametrize('digest, status, refresh', [(A, ChangeStatus.CONTENT_UNCHANGED, False),
                                                     (B, ChangeStatus.SOURCE_REVISED, True)])
def test_revision(index, digest, status, refresh):
    w = window()
    sources = list(w.sources)
    sources[index] = replace(sources[index], etag='new')
    plan = compare_source_metadata(replace(w, sources=tuple(sources)), committed(w))
    assert plan.changes[index].status == ChangeStatus.VERIFY_CONTENT
    result = resolve_content_verification(plan, evidence(plan, digest))
    assert result.changes[index].status == status
    assert result.requires_refresh is refresh


@pytest.mark.parametrize('digest, refresh', [(A, False), (B, True)])
def test_force(digest, refresh):
    w = window()
    plan = compare_source_metadata(w, committed(w), force_content_verification=True)
    assert len(evidence(plan)) == 4
    assert resolve_content_verification(plan, evidence(plan, digest)).requires_refresh is refresh


def test_backwards():
    with pytest.raises(ChangeDetectionError):
        compare_source_metadata(window(), committed(window(('2026-08','2026-09','2026-10','2026-11'))))


@pytest.mark.parametrize('value', ['', 'g'*64, 'a'*63, None])
def test_invalid_digest(value):
    with pytest.raises(ChangeDetectionError):
        VerifiedSource(window().sources[0], value)


def test_normalization():
    assert CommittedSource(window().sources[0], A.upper()).sha256 == A
    assert compare_content(A.upper(), A) == ChangeStatus.CONTENT_UNCHANGED


@pytest.mark.parametrize('kind', ['missing','extra','mismatch'])
def test_bad_evidence(kind):
    plan = compare_source_metadata(window(), None)
    values = evidence(plan)
    month = plan.observed.boundary_month
    if kind == 'missing':
        del values[month]
    elif kind == 'extra':
        values['2020-01'] = values[month]
    else:
        values[month] = replace(values[month], metadata=replace(values[month].metadata, etag='other'))
    with pytest.raises(ChangeDetectionError):
        resolve_content_verification(plan, values)


@pytest.mark.parametrize('kind', ['missing','duplicate','order','gap','bad_metadata'])
def test_invalid_window(kind):
    w = window()
    if kind == 'missing':
        w = replace(w, sources=w.sources[1:])
    elif kind == 'duplicate':
        w = replace(w, sources=(w.sources[0], *w.sources[:-1]))
    elif kind == 'order':
        w = replace(w, sources=w.sources[::-1])
    elif kind == 'gap':
        w = replace(w, logical_months=('2026-06','2026-09','2026-10'))
    else:
        w = replace(w, sources=(replace(w.sources[0], size_bytes=0), *w.sources[1:]))
    with pytest.raises(ChangeDetectionError):
        compare_source_metadata(w, None)


def test_invalid_committed():
    w = window()
    old = committed(w)
    with pytest.raises(ChangeDetectionError):
        compare_source_metadata(w, replace(old, sources=old.sources[:-1]))


def test_deterministic_and_snapshot_bound():
    w = window()
    old = committed(w)
    plan = compare_source_metadata(w, old, force_content_verification=True)
    assert plan == compare_source_metadata(w, old, force_content_verification=True)
    assert resolve_content_verification(plan, evidence(plan)) == resolve_content_verification(plan, evidence(plan))
    assert not resolve_content_verification(plan, evidence(plan)).requires_refresh


def test_reject_modified_plan():
    plan = compare_source_metadata(window(), None)
    with pytest.raises(ChangeDetectionError):
        resolve_content_verification(replace(plan, changes=()), {})
