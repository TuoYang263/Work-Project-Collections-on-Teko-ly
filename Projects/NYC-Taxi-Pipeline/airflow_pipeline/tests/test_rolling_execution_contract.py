import json
from dataclasses import replace

import pytest

from scripts.airflow_raw_ingestion import extract_raw_months
from scripts.execution_contract import build_current_execution_contract
from scripts.rolling_execution_contract import build_rolling_execution_contract as build
from scripts.source_discovery import DiscoveryResult, SourceMetadata, select_window


def candidate(*raw):
    sources = tuple(SourceMetadata(m, "url", "etag", "date", 1) for m in raw)
    return DiscoveryResult(raw[1:], raw[0], sources)


@pytest.mark.parametrize("raw,end", [
    ("2025-10 2025-11 2025-12 2026-01", "2026-02-01"),
    ("2023-11 2023-12 2024-01 2024-02", "2024-03-01"),
    ("2025-12 2026-01 2026-02 2026-03", "2026-04-01"),
    ("2026-09 2026-10 2026-11 2026-12", "2027-01-01"),
])
def test_window(raw, end):
    expected = raw.split()
    boundary, months = select_window(tuple(expected))
    contract = json.loads(json.dumps(build(candidate(boundary, *months))))
    assert extract_raw_months(contract) == expected
    assert contract["logical_months"] == expected[1:]
    assert contract["window_start"] == expected[1] + "-01"
    assert contract["window_end_exclusive"] == end
    assert contract["logical_window"] == {
        "start": expected[1] + "-01", "end_exclusive": end, "anchor": "PICKUP_DATETIME"
    }


def test_same_year_matches_manual_semantics():
    old = build_current_execution_contract({"data_config": {"year": 2023, "months": [1, 2, 3]}})
    del old["year"], old["months"]
    new = build(candidate("2022-12", "2023-01", "2023-02", "2023-03"))
    assert new.pop("logical_months") == ["2023-01", "2023-02", "2023-03"]
    assert new == old


@pytest.mark.parametrize("raw", [
    "2025-10 2025-11 2025-12",
    "2025-10 2025-11 2025-12 2026-01 2026-02",
    "2025-10 2025-11 2025-11 2026-01",
    "2025-10 2025-11 2026-01 2026-02",
    "2025-09 2025-11 2025-12 2026-01",
    "2025-10 2025-12 2025-11 2026-01",
    "2025-10 2025-11 2025-13 2026-01",
    "2008-12 2009-01 2009-02 2009-03",
    "２０２５-10 2025-11 2025-12 2026-01",
])
def test_bad_window(raw):
    with pytest.raises(ValueError):
        build(candidate(*raw.split()))


@pytest.mark.parametrize("indices", [(1, 2, 3), (0, 1, 1, 3), (0, 2, 1, 3)])
def test_bad_sources(indices):
    result = candidate("2025-10", "2025-11", "2025-12", "2026-01")
    with pytest.raises(ValueError, match="Source months"):
        build(replace(result, sources=tuple(result.sources[i] for i in indices)))
