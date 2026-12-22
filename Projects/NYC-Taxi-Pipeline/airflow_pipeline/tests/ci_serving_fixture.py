"""Export a certified offline fixture for the unmodified serving image smoke test.

This test is explicitly selected in CI; it is not part of normal discovery.
"""

import os
from pathlib import Path

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case
from test_serving_cache_activation import activate


def test_export_certified_cache(cache_case):
    root = Path(os.environ["NYC_CI_CACHE_OUTPUT"]) / "cache"
    assert root.is_absolute() and not root.exists()
    inputs, client = cache_case
    before = len(client.submissions)
    pointer = activate(root, inputs)
    assert pointer["gold_release_id"] == inputs["source_dir"].name
    assert len(client.submissions) == before
