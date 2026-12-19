import unittest
from dataclasses import replace

from scripts.refresh_candidate import RefreshCandidate, build_refresh_candidate
from scripts.source_change_detection import (
    ChangeDetectionError,
    ChangeStatus,
    CommittedSource,
    CommittedSourceState,
    VerifiedSource,
    compare_source_metadata,
    resolve_content_verification,
)
from scripts.source_discovery import DiscoveryResult, SourceMetadata

A, B = "a" * 64, "b" * 64


def window(months=("2026-10", "2026-11", "2026-12", "2027-01")):
    return DiscoveryResult(months[1:], months[0], tuple(
        SourceMetadata(m, f"https://example.com/{m}", "etag", "date", 100)
        for m in months
    ))


def committed(w):
    return CommittedSourceState(w.logical_months, w.boundary_month, tuple(
        CommittedSource(s, A) for s in w.sources
    ))


def resolved(w, old=None, digests=None):
    digests = digests or {}
    plan = compare_source_metadata(w, old)
    pending = {c.data_month for c in plan.changes if c.status in
               {ChangeStatus.NEW_SOURCE, ChangeStatus.VERIFY_CONTENT}}
    return resolve_content_verification(plan, {
        s.data_month: VerifiedSource(s, digests.get(s.data_month, A))
        for s in w.sources if s.data_month in pending
    })


class TestRefreshCandidate(unittest.TestCase):
    def test_initial_and_cross_year(self):
        w = window()
        candidate = build_refresh_candidate(resolved(w))
        self.assertEqual(candidate.logical_months, w.logical_months)
        self.assertEqual(candidate.boundary_month, w.boundary_month)
        self.assertEqual(tuple(s.metadata for s in candidate.sources), w.sources)
        self.assertEqual(len(candidate.candidate_id), 72)
        self.assertEqual(candidate, build_refresh_candidate(resolved(w)))

    def test_no_change(self):
        w = window()
        self.assertIsNone(build_refresh_candidate(
            compare_source_metadata(w, committed(w))
        ))

    def test_metadata_only_change(self):
        w = window()
        changed = replace(w, sources=(replace(w.sources[0], etag="new"), *w.sources[1:]))
        self.assertIsNone(build_refresh_candidate(resolved(changed, committed(w))))
        self.assertEqual(
            build_refresh_candidate(resolved(w)).candidate_id,
            build_refresh_candidate(resolved(changed)).candidate_id,
        )

    def test_boundary_revision(self):
        w = window()
        changed = replace(w, sources=(replace(w.sources[0], etag="new"), *w.sources[1:]))
        candidate = build_refresh_candidate(resolved(changed, committed(w), {w.boundary_month: B}))
        self.assertEqual([s.sha256 for s in candidate.sources], [B, A, A, A])
        self.assertNotEqual(candidate.candidate_id, build_refresh_candidate(resolved(w)).candidate_id)

    def test_window_advance_reuses_previous_digests(self):
        w = window()
        next_w = window(("2026-11", "2026-12", "2027-01", "2027-02"))
        candidate = build_refresh_candidate(resolved(next_w, committed(w), {"2027-02": B}))
        self.assertEqual([s.sha256 for s in candidate.sources], [A, A, A, B])
        self.assertNotEqual(candidate.candidate_id, build_refresh_candidate(resolved(w)).candidate_id)

    def test_unresolved_rejected(self):
        with self.assertRaises(ChangeDetectionError):
            build_refresh_candidate(compare_source_metadata(window(), None))

    def test_forged_plan_rejected(self):
        plan = resolved(window())
        with self.assertRaises(ChangeDetectionError):
            build_refresh_candidate(replace(plan, changes=plan.changes[:-1]))

    def test_duplicate_evidence_rejected(self):
        plan = resolved(window())
        with self.assertRaises(ChangeDetectionError):
            build_refresh_candidate(replace(plan, verified_sources=(*plan.verified_sources, plan.verified_sources[0])))

    def test_incomplete_or_reordered_sources_rejected(self):
        candidate = build_refresh_candidate(resolved(window()))
        for sources in (candidate.sources[:-1], tuple(reversed(candidate.sources))):
            with self.subTest(sources=sources), self.assertRaises(ChangeDetectionError):
                RefreshCandidate(candidate.logical_months, candidate.boundary_month, sources)

    def test_content_identity_includes_logical_window(self):
        a = build_refresh_candidate(resolved(window()))
        b = build_refresh_candidate(resolved(window(("2026-11", "2026-12", "2027-01", "2027-02"))))
        self.assertNotEqual(a.candidate_id, b.candidate_id)


if __name__ == "__main__":
    unittest.main()
