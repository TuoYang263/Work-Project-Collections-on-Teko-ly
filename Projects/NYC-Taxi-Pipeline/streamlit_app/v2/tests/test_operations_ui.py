"""R5.5A-2: Operations Center UI acceptance tests."""

import unittest

from pathlib import Path

from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from serving_client import ServingClient, ServingError


SUMMARY_ENDPOINT = "/api/v1/operations/summary"
HISTORY_ENDPOINT = "/api/v1/operations/history"


def make_summary():

    return {
        "schema_version": 1,
        "serving_mode": "CACHED",
        "gold_release_id": "test-release-a",
        "activation_id": "a" * 64,
        "logical_window": {
            "start": "2023-01-01",
            "end_exclusive": "2023-04-01",
            "anchor": "PICKUP_DATETIME",
        },
        "data": {
            "evidence_source": "CERTIFIED_CACHE",
            "cache_integrity": "VERIFIED",
            "publication_status": "VERIFIED_AT_CERTIFICATION",
            "reconciliation_status": "VERIFIED_AT_CERTIFICATION",
            "quality_gate_status": "NOT_AVAILABLE",
            "pipeline_status": "UNKNOWN",
            "live_status_available": False,
            "table_count": 1,
            "file_count": 1,
            "total_row_count": 100,
            "tables": [
                {
                    "table_name": "test_table",
                    "row_count": 100,
                    "file_count": 1,
                }
            ],
        },
    }


def make_history():

    return {
        "schema_version": 1,
        "evidence_mode": "HISTORICAL_SNAPSHOT",
        "generated_at": "2026-01-01T10:00:00Z",
        "live_status_available": False,
        "runs": [
            {
                "dag_id": "nyc_taxi_medallion_delta",
                "status": "FAILED",
                "provenance": "OBSERVED_WORKFLOW_RUN",
                "started_at": "2026-01-01T09:00:00Z",
                "finished_at": "2026-01-01T09:05:00Z",
                "failure_stage": "gold_aggregate_delta",
                "run_ref": "b" * 64,
                "private_log": "MUST_NOT_BE_DISPLAYED",
            },
            {
                "dag_id": "nyc_lifecycle_probe",
                "status": "SUCCEEDED",
                "provenance": "OBSERVED_TEST_RUN",
                "started_at": "2026-01-01T08:00:00Z",
                "finished_at": "2026-01-01T08:01:00Z",
                "failure_stage": None,
                "run_ref": "c" * 64,
            },
        ],
        "publication_events": [
            {
                "event_type": event,
                "gold_release_id": release,
                "activation_id": activation * 64,
                "publication_status": "PUBLISHED_VERIFIED",
                "reconciliation_status": "RECONCILED",
                "reconciled_table_count": 6,
                "provenance": "HISTORICAL_ACCEPTANCE",
            }
            for event, release, activation in [
                ("PUBLICATION", "test-release-a", "a"),
                ("PUBLICATION", "test-release-b", "b"),
                ("ROLLBACK", "test-release-a", "c"),
            ]
        ],
        "documented_incidents": [
            {
                "incident_code": "COPY_PERMISSION_FAILURE",
                "recovery_status": "RECOVERED",
                "provenance": "DOCUMENTED_HISTORICAL_ACCEPTANCE",
                "source_document": (
                    "nyc_v2_r45e_publication_acceptance.md"
                ),
            }
        ],
    }


class OperationsUITests(unittest.TestCase):

    def render_page(
        self,
        *,
        summary_available=True,
        history_available=True,
    ):

        def mock_get_json(
            endpoint,
            **parameters,
        ):

            if (
                endpoint == SUMMARY_ENDPOINT
                and summary_available
            ):

                return make_summary()

            if (
                endpoint == HISTORY_ENDPOINT
                and history_available
            ):

                return make_history()

            raise ServingError(
                "Test evidence unavailable",
                status_code=503,
            )

        with patch.object(
            ServingClient,
            "get_json",
            side_effect=mock_get_json,
        ):

            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            )

            app.run()

            app.sidebar.button(
                key="nav_Platform Operations Center"
            ).click().run()

        self.assertFalse(app.exception)

        return app

    @staticmethod
    def metric_values(app):

        return {
            metric.label: metric.value
            for metric in app.metric
        }

    def test_normal_operations_view(self):

        app = self.render_page()

        metrics = self.metric_values(app)

        self.assertEqual(
            metrics["Certified Gold tables"],
            "1",
        )

        self.assertEqual(
            metrics["Historical runs"],
            "2",
        )

        self.assertEqual(
            metrics["Publication events"],
            "3",
        )

        self.assertEqual(
            metrics["Documented incidents"],
            "1",
        )

        self.assertEqual(
            len(app.dataframe),
            7,
        )

        self.assertFalse(app.warning)

    def test_history_unavailable(self):

        app = self.render_page(
            history_available=False
        )

        self.assertIn(
            "Certified Gold tables",
            self.metric_values(app),
        )

        self.assertNotIn(
            "Historical runs",
            self.metric_values(app),
        )

        self.assertTrue(
            any(
                "Historical operations evidence is unavailable"
                in warning.value
                for warning in app.warning
            )
        )

    def test_cache_unavailable(self):

        app = self.render_page(
            summary_available=False
        )

        self.assertIn(
            "Historical runs",
            self.metric_values(app),
        )

        self.assertNotIn(
            "Certified Gold tables",
            self.metric_values(app),
        )

        self.assertTrue(
            any(
                "Certified cache evidence is unavailable"
                in warning.value
                for warning in app.warning
            )
        )

    def test_both_unavailable(self):

        app = self.render_page(
            summary_available=False,
            history_available=False,
        )

        self.assertEqual(
            len(app.metric),
            0,
        )

        self.assertEqual(
            len(app.warning),
            2,
        )

    def test_public_evidence_projection(self):

        app = self.render_page()

        for dataframe in app.dataframe:

            self.assertNotIn(
                "private_log",
                dataframe.value.columns,
            )

            self.assertNotIn(
                "MUST_NOT_BE_DISPLAYED",
                dataframe.value.to_string(),
            )

    def test_unknown_status_is_preserved(self):

        app = self.render_page()

        checks = app.dataframe[0].value

        statuses = dict(
            zip(
                checks["Check"],
                checks["Status"],
            )
        )

        self.assertEqual(
            statuses["Quality gate"],
            "NOT_AVAILABLE",
        )

        self.assertEqual(
            statuses["Live pipeline status"],
            "UNKNOWN",
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
