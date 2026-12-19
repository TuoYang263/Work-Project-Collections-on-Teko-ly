"""Build a full refresh from discovery without accepting DAG overrides."""

from datetime import date

from scripts.airflow_raw_ingestion import extract_raw_months
from scripts.source_discovery import DiscoveryResult, WINDOW_MONTHS, shift_month


def build_rolling_execution_contract(result: DiscoveryResult) -> dict:
    months = result.logical_months
    if len(months) != WINDOW_MONTHS:
        raise ValueError("Expected three logical months")

    contract = {
        "mode": "CONFIGURED_FULL_REFRESH",
        "read_scope": {
            "raw_file_months": [result.boundary_month, *months],
            "boundary_policy": "INCLUDE_PREVIOUS_MONTH",
        },
    }
    raw = extract_raw_months(contract)
    if any(not month.isascii() for month in raw):
        raise ValueError("Expected ASCII YYYY-MM")
    if any(shift_month(a, 1) != b for a, b in zip(raw, raw[1:])):
        raise ValueError("Boundary and logical months must be consecutive")
    if [source.data_month for source in result.sources] != raw:
        raise ValueError("Source months do not match the read scope")

    start = date.fromisoformat(months[0] + "-01").isoformat()
    end = date.fromisoformat(shift_month(months[-1], 1) + "-01").isoformat()
    return {
        **contract,
        "logical_months": list(months),
        "window_start": start,
        "window_end_exclusive": end,
        "write_scope": "FULL_TABLE_OVERWRITE",
        "state_mode": "STATELESS",
        "rerun_semantics": "RECOMPUTE_CONFIGURED_WINDOW",
        "logical_window": {
            "start": start,
            "end_exclusive": end,
            "anchor": "PICKUP_DATETIME",
        },
    }
