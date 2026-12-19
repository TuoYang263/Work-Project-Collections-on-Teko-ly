"""Check Gold filter arguments without starting Spark or writing Delta."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from scripts.execution_contract import build_current_execution_contract
from scripts.rolling_execution_contract import build_rolling_execution_contract
from scripts.source_discovery import DiscoveryResult, SourceMetadata


@pytest.fixture
def pipeline(monkeypatch):
    for name in (
        "pyspark", "pyspark.sql", "pyspark.sql.types", "delta",
        "scripts.transform_trip_data_spark", "scripts.get_bigquery_client",
        "scripts.load_nyc_yellow_taxi_data",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(__file__).resolve().parents[1] / "scripts/delta_medallion_pipeline.py"
    spec = importlib.util.spec_from_file_location("gold_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.get_spark = MagicMock()
    module.require_nyc_local_timestamps = MagicMock()
    module.filter_timestamp_window = MagicMock()
    return module


class StopAfterFilters(Exception):
    pass


@pytest.mark.parametrize("mode,start,end", [
    ("rolling", "2025-11-01", "2026-02-01"),
    ("manual", "2023-01-01", "2023-04-01"),
    ("backfill", "2024-02-01", "2024-03-01"),
])
def test_gold_filter_bounds(pipeline, mode, start, end):
    if mode == "rolling":
        raw = ("2025-10", "2025-11", "2025-12", "2026-01")
        sources = tuple(SourceMetadata(m, "url", "etag", "date", 1) for m in raw)
        contract = build_rolling_execution_contract(
            DiscoveryResult(raw[1:], raw[0], sources)
        )
    else:
        settings = {"data_config": {"year": 2023, "months": [1, 2, 3]}}
        conf = {"backfill": {"year": 2024, "month": 2}} if mode == "backfill" else {}
        contract = build_current_execution_contract(settings, conf)

    df = pipeline.get_spark.return_value.read.format.return_value.load.return_value
    df.columns = []
    pipeline.log_spark_baseline = MagicMock(side_effect=StopAfterFilters)
    with pytest.raises(StopAfterFilters):
        pipeline.write_gold(contract)
    assert pipeline.filter_timestamp_window.call_args_list == [
        call(df, timestamp_column=column, window_start=start, window_end_exclusive=end)
        for column in ("tpep_pickup_datetime", "tpep_dropoff_datetime")
    ]
