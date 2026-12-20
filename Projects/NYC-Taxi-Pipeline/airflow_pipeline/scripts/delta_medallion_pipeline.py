# scripts/delta_medallion_pipeline.py
# Medallion (Bronze -> Silver -> Gold) pipeline using Delta Lake + Spark
# Bronze: ingest raw monthly parquet -> Delta
# Silver: clean/standardize
# Gold: aggregate hourly summary & zone daily summaries
# Optional: export Gold hourly summary -> BigQuery

import os
import sys
import time
from functools import reduce
from typing import List
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import TimestampNTZType

# --- Make parent (project root) importable ---
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# --- Robust imports (works whether files are in the root path or in scripts/) ---
try:
    from scripts import config
except Exception:
    import config

try:
    from scripts.load_nyc_yellow_taxi_data import download_to_local
except Exception:
    from load_nyc_yellow_taxi_data import download_to_local

try:
    from scripts.transform_trip_data_spark import transform_trip_data
except Exception:
    from transform_trip_data_spark import transform_trip_data

try:
    from scripts.logger import get_logger
except Exception:
    from logger import get_logger

try:
    from scripts.get_bigquery_client import get_bigquery_client
except Exception:
    from get_bigquery_client import get_bigquery_client

try:
    from scripts.execution_contract import (
        build_current_execution_contract,
    )
except Exception:
    from execution_contract import (
        build_current_execution_contract,
    )

# Optional: delta-spark helper (if available in env)
try:
    from delta import configure_spark_with_delta_pip
except Exception:
    configure_spark_with_delta_pip = None  # fall back to plain builder

logger = get_logger()

# ---------- Paths (default under <BASE_DIR>/data/delta/*) ----------
BASE_DIR = getattr(config, "BASE_DIR", PROJECT_ROOT)
DELTA_BASE = os.path.join(BASE_DIR, "data", "delta")

REFERENCE_DIR = os.path.join(BASE_DIR, "data", "reference")
TAXI_ZONE_LOOKUP = os.path.join(
    REFERENCE_DIR,
    "taxi_zone_lookup.csv",
)

BRONZE_TRIPS = os.path.join(DELTA_BASE, "bronze", "trips")  # raw delta
SILVER_TRIPS = os.path.join(DELTA_BASE, "silver", "trips_clean")  # cleaned
GOLD_SUMMARY_HOURLY = os.path.join(DELTA_BASE, "gold", "trip_summary_hourly")
GOLD_ZONE_PICKUP_DAILY = os.path.join(DELTA_BASE, "gold", "zone_summary_pickup_daily")
GOLD_ZONE_DROPOFF_DAILY = os.path.join(DELTA_BASE, "gold", "zone_summary_dropoff_daily")
GOLD_FLOW_IMBALANCE_DAILY = os.path.join(
    DELTA_BASE,
    "gold",
    "flow_imbalance_daily",
)
GOLD_AIRPORT_ECONOMICS_DAILY = os.path.join(
    DELTA_BASE,
    "gold",
    "airport_economics_daily",
)
GOLD_OD_CORRIDOR_DAILY = os.path.join(
    DELTA_BASE,
    "gold",
    "od_corridor_daily",
)
GOLD_WINDOW_COLUMNS = {
    "trip_summary_hourly": "pickup_hour",
    "zone_summary_pickup_daily": "pickup_day",
    "zone_summary_dropoff_daily": "dropoff_day",
    "flow_imbalance_daily": "service_day",
    "airport_economics_daily": "service_day",
    "od_corridor_daily": "service_day",
}


DEFAULT_GOLD_PATHS = {
    "trip_summary_hourly": GOLD_SUMMARY_HOURLY,
    "zone_summary_pickup_daily": GOLD_ZONE_PICKUP_DAILY,
    "zone_summary_dropoff_daily": GOLD_ZONE_DROPOFF_DAILY,
    "flow_imbalance_daily": GOLD_FLOW_IMBALANCE_DAILY,
    "airport_economics_daily": GOLD_AIRPORT_ECONOMICS_DAILY,
    "od_corridor_daily": GOLD_OD_CORRIDOR_DAILY,
}


def resolve_gold_output_paths(
    execution_contract: dict,
    *,
    candidate_root: str | None = None,
) -> dict[str, str]:
    """Resolve Gold write paths without writing any data."""

    if candidate_root is None:
        return dict(DEFAULT_GOLD_PATHS)

    if execution_contract.get("write_scope") != "FULL_TABLE_OVERWRITE":
        raise ValueError("Gold candidates require FULL_TABLE_OVERWRITE")

    if not isinstance(candidate_root, str) or not candidate_root.strip():
        raise ValueError("candidate_root must be a non-empty path")

    root = Path(candidate_root).expanduser().resolve()

    candidate_paths = {name: str(root / name) for name in DEFAULT_GOLD_PATHS}

    for name, raw_path in candidate_paths.items():
        target = Path(raw_path)

        for legacy_path in DEFAULT_GOLD_PATHS.values():
            legacy = Path(legacy_path).resolve()

            if target == legacy or target in legacy.parents or legacy in target.parents:
                raise ValueError(f"Candidate path overlaps legacy Gold data: {name}")

        if target.exists():
            raise ValueError(f"Candidate output already exists: {name}")

    if root.exists():
        raise ValueError(f"Candidate root already exists: {root}")

    return candidate_paths


AIRPORT_ZONE_CODES = {
    "JFK Airport": "JFK",
    "LaGuardia Airport": "LGA",
    "Newark Airport": "EWR",
}

for p in [
    BRONZE_TRIPS,
    SILVER_TRIPS,
    GOLD_SUMMARY_HOURLY,
    GOLD_ZONE_PICKUP_DAILY,
    GOLD_ZONE_DROPOFF_DAILY,
    GOLD_FLOW_IMBALANCE_DAILY,
    GOLD_AIRPORT_ECONOMICS_DAILY,
    GOLD_OD_CORRIDOR_DAILY,
]:
    os.makedirs(p, exist_ok=True)

# ---------- Spark ----------
from pyspark.sql import SparkSession


def get_spark(app_name: str = "NYC Medallion (Delta)") -> SparkSession:
    """
    Create or get a SparkSession with Delta Lake support enabled.
    This function makes sure we always use a session configured with Delta,
    even if another plain Spark session was created before.
    """

    # 1) If an active Spark session exists but Delta is not enabled,
    #    stop it to avoid reusing a misconfigured session.
    active = SparkSession.getActiveSession()
    if active:
        exts = active.conf.get("spark.sql.extensions", "")
        if "DeltaSparkSessionExtension" not in exts:
            try:
                active.stop()
            except Exception:
                pass

    # 2) Try to import Delta's helper inside the function (not at module level).
    #    This avoids the case where module import failed before Delta was installed.
    try:
        from delta import configure_spark_with_delta_pip  # type: ignore
    except Exception:
        configure_spark_with_delta_pip = None  # noqa: F811

    # 3) Build SparkSession with Delta configurations.
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.databricks.delta.schema.autoMerge.enabled", "true")
        .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0")
    )

    # 4) If Delta helper is available, wrap the builder with it; otherwise fallback.
    spark = (
        configure_spark_with_delta_pip(builder).getOrCreate()
        if configure_spark_with_delta_pip is not None
        else builder.getOrCreate()
    )

    # 5) Final validation: make sure Delta extension is actually enabled.
    exts = spark.conf.get("spark.sql.extensions", "")
    if "DeltaSparkSessionExtension" not in exts:
        raise RuntimeError(f"Delta not enabled. current spark.sql.extensions={exts}")

    return spark


# ---------- Spark baseline instrumentation ----------

BASELINE_SPARK_CONF_KEYS = [
    "spark.sql.shuffle.partitions",
    "spark.sql.adaptive.enabled",
    "spark.sql.autoBroadcastJoinThreshold",
]


def log_spark_baseline(
    spark: SparkSession,
    label: str,
) -> None:
    """
    Log Spark runtime and configuration metadata without touching
    DataFrame execution.
    """
    logger.info(f"[BASELINE][{label}] spark_version={spark.version}")
    logger.info(f"[BASELINE][{label}] master={spark.sparkContext.master}")
    logger.info(
        f"[BASELINE][{label}] "
        f"default_parallelism={spark.sparkContext.defaultParallelism}"
    )

    for key in BASELINE_SPARK_CONF_KEYS:
        try:
            value = spark.conf.get(key)
        except Exception:
            value = "<unset>"

        logger.info(f"[BASELINE][{label}] {key}={value}")


def log_physical_plan(
    df: DataFrame,
    label: str,
) -> None:
    """
    Print the formatted Spark physical plan without triggering
    an explicit DataFrame action.
    """
    logger.info(f"[BASELINE][{label}] formatted_physical_plan_start")

    df.explain(mode="formatted")

    logger.info(f"[BASELINE][{label}] formatted_physical_plan_end")


def parse_raw_file_month(
    raw_file_month: str,
) -> tuple[int, int]:
    try:
        year_text, month_text = raw_file_month.split("-")
        year = int(year_text)
        month = int(month_text)
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            f"Invalid raw file month: {raw_file_month!r}. " "Expected YYYY-MM."
        ) from exc

    if raw_file_month != f"{year:04d}-{month:02d}":
        raise ValueError(
            f"Invalid raw file month: {raw_file_month!r}. " "Expected YYYY-MM."
        )

    if month < 1 or month > 12:
        raise ValueError(f"Invalid raw file month: {raw_file_month!r}")

    return year, month


def resolve_raw_file_paths(
    raw_file_months: List[str],
) -> List[str]:
    if not raw_file_months:
        raise ValueError("read_scope.raw_file_months must not be empty")

    local_paths = []

    for raw_file_month in raw_file_months:
        year, month = parse_raw_file_month(raw_file_month)

        downloaded_paths = download_to_local(
            year,
            [month],
        )

        if len(downloaded_paths) != 1:
            raise RuntimeError(
                "Required raw file month unavailable: " f"{raw_file_month}"
            )

        local_paths.extend(downloaded_paths)

    return local_paths


def resolve_bronze_s3_paths(
    raw_file_months: List[str],
    raw_references: list[dict],
    s3_client=None,
) -> List[str]:
    """Resolve validated S3 raw versions to local Bronze inputs."""

    from scripts.s3_raw_ingestion import create_s3_client
    from scripts.s3_raw_reader import resolve_versioned_raw_paths

    if not raw_references:
        raise ValueError("Bronze requires versioned S3 raw references")

    if s3_client is None:
        s3_client = create_s3_client(
            region=os.getenv("AWS_REGION", "eu-central-1"),
            profile=os.getenv("AWS_PROFILE") or None,
        )

    output_dir = os.path.join(
        config.TMP_PARQUET_PATH,
        "bronze_versioned_raw",
    )

    return resolve_versioned_raw_paths(
        s3_client=s3_client,
        raw_file_months=raw_file_months,
        raw_references=raw_references,
        output_dir=output_dir,
    )


# ---------- Bronze ----------
def write_bronze(
    raw_file_months: List[str],
    raw_references: list[dict] | None = None,
    s3_client=None,
) -> str:
    """
    Ingest raw monthly parquet files and persist as a single Delta table (Bronze).
    Adds _ingest_time and partitions by pickup_day (if pickup timestsamp exists).
    """
    if not raw_references:
        raise ValueError("Bronze requires versioned S3 raw references")

    spark = get_spark("Bronze Ingest (Delta)")
    logger.info(
        f"[DEBUG] spark.sql.extensions = {spark.conf.get('spark.sql.extensions')}"
    )
    logger.info("[Bronze] read_scope " f"raw_file_months={raw_file_months}")

    local_paths = resolve_bronze_s3_paths(
        raw_file_months=raw_file_months,
        raw_references=raw_references,
        **({"s3_client": s3_client} if s3_client is not None else {}),
    )
    if not local_paths:
        raise RuntimeError("No input files found for Bronze ingest.")

    dfs = []
    for p in local_paths:
        uri = f"file:///{p.replace(os.sep, '/')}"
        logger.info(f"[Bronze] Reading raw parquet: {uri}")
        dfs.append(spark.read.parquet(uri))

    bronze_df = dfs[0]
    for df in dfs[1:]:
        bronze_df = bronze_df.unionByName(df, allowMissingColumns=True)

    bronze_df = bronze_df.withColumn("_ingest_time", F.current_timestamp())

    # If pickup column exists, cast & add pickup_day for partitioning
    has_pickup = "tpep_pickup_datetime" in [c.lower() for c in bronze_df.columns]
    writer = (
        bronze_df.write.mode("overwrite")
        .format("delta")
        .option("overwriteSchema", "true")
        .option("mergeSchema", "true")
    )

    if has_pickup and "tpep_pickup_datetime" in bronze_df.columns:
        # TLC business timestamps must preserve local clock time.
        for name in (
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
        ):
            if name not in bronze_df.columns:
                raise ValueError(f"Missing required Bronze timestamp: {name}")

            if not isinstance(
                bronze_df.schema[name].dataType,
                TimestampNTZType,
            ):
                raise ValueError(f"Bronze requires TIMESTAMP_NTZ: {name}")

        # Keep original NTZ values; derive the local business date.
        bronze_df = bronze_df.withColumn(
            "pickup_day",
            F.to_date(F.col("tpep_pickup_datetime")),
        )

        writer = (
            bronze_df.write.mode("overwrite")
            .format("delta")
            .option("overwriteSchema", "true")
            .option("mergeSchema", "true")
            .partitionBy("pickup_day")
        )

    logger.info(f"[Bronze] Writing Delta table at: {BRONZE_TRIPS}")
    writer.save(BRONZE_TRIPS)
    return BRONZE_TRIPS


# ---------- Silver ----------
def write_silver() -> str:
    """
    Read Bronze Delta, apply cleaning/standardization (reuse transform_trip_data),
    and persist Silver Delta.
    """
    spark = get_spark("Silver Clean (Delta)")
    logger.info(
        f"[DEBUG] spark.sql.extensions = {spark.conf.get('spark.sql.extensions')}"
    )

    logger.info(f"[Silver] Loading Bronze from: {BRONZE_TRIPS}")
    bronze = spark.read.format("delta").load(BRONZE_TRIPS)

    logger.info("[Silver] Applying transformations...")
    silver = transform_trip_data(bronze)  # your existing cleaning logic

    logger.info(f"[Silver] Writing Delta to: {SILVER_TRIPS}")
    (
        silver.write.mode("overwrite")
        .format("delta")
        .option("overwriteSchema", "true")
        .save(SILVER_TRIPS)
    )
    return SILVER_TRIPS


def build_hourly_summary(df: DataFrame) -> DataFrame:
    """
    Build hourly Gold summary using NYC local business time.

    pickup_hour remains TIMESTAMP_NTZ.
    """
    pickup = F.col("tpep_pickup_datetime")

    hour_start = F.make_timestamp_ntz(
        F.year(pickup),
        F.month(pickup),
        F.dayofmonth(pickup),
        F.hour(pickup),
        F.lit(0),
        F.lit(0),
    )

    return (
        df.withColumn("pickup_hour", hour_start)
        .groupBy("pickup_hour")
        .agg(
            F.count("*").alias("trip_count"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
            F.round(F.avg("tip_amount"), 2).alias("avg_tip"),
            F.sum("passenger_count").alias("total_passengers"),
            F.round(F.avg("trip_distance"), 2).alias("avg_distance"),
        )
        .orderBy("pickup_hour")
    )


# ---------- Gold ----------
def filter_timestamp_window(
    df: DataFrame,
    timestamp_column: str,
    window_start: str,
    window_end_exclusive: str,
) -> DataFrame:
    """
    Filter NYC local business time using
    half-open [start, end) NTZ boundaries.
    """
    start = F.lit(window_start).cast("timestamp_ntz")
    end = F.lit(window_end_exclusive).cast("timestamp_ntz")

    return df.filter(
        (F.col(timestamp_column) >= start) & (F.col(timestamp_column) < end)
    )


def write_delta_table(
    df: DataFrame,
    target_path: str,
    execution_contract: dict,
    label: str,
    window_column: str | None = None,
) -> str:
    """
    Write a Delta table according to the execution contract.

    Supported scopes:
        FULL_TABLE_OVERWRITE
        WINDOW_REPLACE
    """
    write_scope = execution_contract.get("write_scope")

    if write_scope == "FULL_TABLE_OVERWRITE":
        logger.info(
            f"[DeltaWrite][{label}] " f"scope={write_scope}, " f"target={target_path}"
        )

        (df.write.mode("overwrite").format("delta").save(target_path))

        return target_path

    if write_scope == "WINDOW_REPLACE":
        if not window_column:
            raise ValueError("WINDOW_REPLACE requires window_column")

        logical_window = execution_contract.get("logical_window")

        if not logical_window:
            raise ValueError("WINDOW_REPLACE requires logical_window")

        window_start = logical_window.get("start")
        window_end_exclusive = logical_window.get("end_exclusive")

        if not window_start or not window_end_exclusive:
            raise ValueError(
                "WINDOW_REPLACE requires logical_window " "start and end_exclusive"
            )

        predicate = (
            f"{window_column} >= '{window_start}' "
            f"AND {window_column} < "
            f"'{window_end_exclusive}'"
        )

        logger.info(
            f"[DeltaWrite][{label}] "
            f"scope={write_scope}, "
            f"window_column={window_column}, "
            f"predicate={predicate}, "
            f"target={target_path}"
        )

        (
            df.write.mode("overwrite")
            .format("delta")
            .option(
                "replaceWhere",
                predicate,
            )
            .save(target_path)
        )

        return target_path

    raise ValueError("Unsupported write_scope for Delta writer: " f"{write_scope!r}")


def require_nyc_local_timestamps(
    df: DataFrame,
    *,
    layer: str,
) -> None:
    """Reject data that does not preserve NYC local clock time."""

    for name in (
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
    ):
        if name not in df.columns:
            raise ValueError(f"{layer} missing required timestamp column: {name}")

        actual_type = df.schema[name].dataType

        if not isinstance(actual_type, TimestampNTZType):
            raise ValueError(
                f"{layer} requires TIMESTAMP_NTZ for {name}; "
                f"found {actual_type.simpleString()}. "
                "Rebuild from verified source data."
            )


def write_gold(
    execution_contract: dict,
    hourly_only: bool = False,
    hourly_output_path: str | None = None,
    candidate_root: str | None = None,
) -> dict:
    """
    Build Gold Delta tables:
    - trip_summary_hourly
    - zone_summary_pickup_daily
    - zone_summary_dropoff_daily
    - flow_imbalance_daily
    - airport_economics_daily
    - od_corridor_daily
    """
    if candidate_root is not None and hourly_only:
        raise ValueError("Candidate releases require all six Gold tables")

    if candidate_root is not None and hourly_output_path is not None:
        raise ValueError("hourly_output_path cannot be used with candidate_root")

    output_paths = resolve_gold_output_paths(
        execution_contract,
        candidate_root=candidate_root,
    )

    if hourly_output_path is not None:
        output_paths["trip_summary_hourly"] = hourly_output_path

    spark = get_spark("Gold Aggregate (Delta)")
    logger.info(
        f"[DEBUG] spark.sql.extensions = {spark.conf.get('spark.sql.extensions')}"
    )

    aqe_override = os.getenv("NYC_SPARK_AQE")

    if aqe_override is not None:
        spark.conf.set(
            "spark.sql.adaptive.enabled",
            aqe_override.lower(),
        )

    shuffle_override = os.getenv("NYC_SPARK_SHUFFLE_PARTITIONS")

    if shuffle_override is not None:
        shuffle_partitions = int(shuffle_override)

        if shuffle_partitions <= 0:
            raise ValueError("NYC_SPARK_SHUFFLE_PARTITIONS must be greater than 0")

        spark.conf.set(
            "spark.sql.shuffle.partitions",
            str(shuffle_partitions),
        )

    df = spark.read.format("delta").load(SILVER_TRIPS)

    require_nyc_local_timestamps(
        df,
        layer="Silver",
    )

    # Minimal additional DQ filters (already mostly done in transform)
    filters = []
    for c in ["fare_amount", "trip_distance", "passenger_count", "total_amount"]:
        if c in df.columns:
            filters.append(F.col(c) > 0)
    if filters:
        df = df.filter(reduce(lambda a, b: a & b, filters))

    # Time Range Filtering
    logical_window = execution_contract["logical_window"]

    window_start = logical_window["start"]
    window_end_exclusive = logical_window["end_exclusive"]

    logger.info(
        "[Gold] execution_contract "
        f"logical_window={logical_window}, "
        f"write_scope={execution_contract['write_scope']}"
    )

    gold_input = df

    pickup_window_df = filter_timestamp_window(
        gold_input,
        timestamp_column="tpep_pickup_datetime",
        window_start=window_start,
        window_end_exclusive=window_end_exclusive,
    )

    dropoff_window_df = filter_timestamp_window(
        gold_input,
        timestamp_column="tpep_dropoff_datetime",
        window_start=window_start,
        window_end_exclusive=window_end_exclusive,
    )

    log_spark_baseline(
        spark=spark,
        label="gold_pickup_window",
    )

    # Hourly summary
    summary_hourly = build_hourly_summary(pickup_window_df)

    log_spark_baseline(
        spark=spark,
        label="gold_hourly_summary",
    )

    log_physical_plan(
        df=summary_hourly,
        label="gold_hourly_summary",
    )

    hourly_target = output_paths["trip_summary_hourly"]

    logger.info(f"[Gold] Writing hourly summary to: {hourly_target}")

    started_at = time.perf_counter()

    write_delta_table(
        summary_hourly,
        target_path=hourly_target,
        execution_contract=execution_contract,
        label="trip_summary_hourly",
        window_column=GOLD_WINDOW_COLUMNS["trip_summary_hourly"],
    )

    elapsed_seconds = time.perf_counter() - started_at

    logger.info(
        f"[BASELINE][gold_hourly_summary] " f"write_wall_seconds={elapsed_seconds:.3f}"
    )

    if hourly_only:
        return {
            "hourly_summary": hourly_target,
        }

    # Zone passenger-flow imbalance
    flow_imbalance = build_zone_flow_imbalance(
        pickup_window_df,
        dropoff_window_df,
    )

    flow_imbalance = enrich_with_taxi_zone(
        flow_imbalance,
        spark,
    )

    logger.info(
        f"[Gold] Writing flow imbalance daily to: {output_paths['flow_imbalance_daily']}"
    )

    write_delta_table(
        flow_imbalance,
        target_path=output_paths["flow_imbalance_daily"],
        execution_contract=execution_contract,
        label="flow_imbalance_daily",
        window_column=GOLD_WINDOW_COLUMNS["flow_imbalance_daily"],
    )

    # Airport economics
    airport_economics = build_airport_economics_daily(
        pickup_window_df,
        dropoff_window_df,
        spark,
    )

    logger.info(
        f"[Gold] Writing airport economics daily to: {output_paths['airport_economics_daily']}"
    )

    write_delta_table(
        airport_economics,
        target_path=output_paths["airport_economics_daily"],
        execution_contract=execution_contract,
        label="airport_economics_daily",
        window_column=GOLD_WINDOW_COLUMNS["airport_economics_daily"],
    )

    # OD corridor intelligence
    od_corridor = build_od_corridor_daily(
        pickup_window_df,
        spark,
    )

    logger.info(
        f"[Gold] Writing OD corridor daily to: {output_paths['od_corridor_daily']}"
    )

    write_delta_table(
        od_corridor,
        target_path=output_paths["od_corridor_daily"],
        execution_contract=execution_contract,
        label="od_corridor_daily",
        window_column=GOLD_WINDOW_COLUMNS["od_corridor_daily"],
    )

    # Zone summaries (daily) for pickup & dropoff
    def write_zone_summary(
        loc: str,
        out_path: str,
        source_df: DataFrame,
    ):
        # loc = 'pickup' | 'dropoff'
        time_col = F.to_date(F.col(f"tpep_{loc}_datetime")).alias(f"{loc}_day")
        zone_col = F.col("pulocationid" if loc == "pickup" else "dolocationid").alias(
            "zone_id"
        )

        zdf = (
            source_df.withColumn(f"{loc}_day", time_col)
            .withColumn("zone_id", zone_col)
            .groupBy(f"{loc}_day", "zone_id")
            .agg(
                F.count("*").alias("trip_count"),
                F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
                F.round(F.avg("tip_amount"), 2).alias("avg_tip"),
                F.sum("passenger_count").alias("total_passengers"),
                F.round(F.avg("trip_distance"), 2).alias("avg_distance"),
            )
            .orderBy(f"{loc}_day", "zone_id")
        )
        logger.info(f"[Gold] Writing zone summary ({loc}) to: {out_path}")

        label = f"zone_summary_{loc}_daily"

        write_delta_table(
            zdf,
            target_path=out_path,
            execution_contract=execution_contract,
            label=label,
            window_column=GOLD_WINDOW_COLUMNS[label],
        )

    write_zone_summary(
        "pickup",
        output_paths["zone_summary_pickup_daily"],
        pickup_window_df,
    )
    write_zone_summary(
        "dropoff",
        output_paths["zone_summary_dropoff_daily"],
        dropoff_window_df,
    )

    return {
        "hourly_summary": hourly_target,
        "zone_pickup_daily": output_paths["zone_summary_pickup_daily"],
        "zone_dropoff_daily": output_paths["zone_summary_dropoff_daily"],
        "flow_imbalance_daily": output_paths["flow_imbalance_daily"],
        "airport_economics_daily": output_paths["airport_economics_daily"],
        "od_corridor_daily": output_paths["od_corridor_daily"],
    }


def build_zone_flow_imbalance(
    pickup_df: DataFrame,
    dropoff_df: DataFrame,
) -> DataFrame:
    pickups = (
        pickup_df.withColumn(
            "service_day",
            F.to_date(F.col("tpep_pickup_datetime")),
        )
        .groupBy(
            "service_day",
            F.col("pulocationid").alias("zone_id"),
        )
        .agg(
            F.count("*").alias("pickup_count"),
        )
    )

    dropoffs = (
        dropoff_df.withColumn(
            "service_day",
            F.to_date(F.col("tpep_dropoff_datetime")),
        )
        .groupBy(
            "service_day",
            F.col("dolocationid").alias("zone_id"),
        )
        .agg(
            F.count("*").alias("dropoff_count"),
        )
    )

    return (
        pickups.join(
            dropoffs,
            on=["service_day", "zone_id"],
            how="full",
        )
        .fillna(
            0,
            subset=["pickup_count", "dropoff_count"],
        )
        .withColumn(
            "total_flow",
            F.col("pickup_count") + F.col("dropoff_count"),
        )
        .withColumn(
            "flow_imbalance",
            F.round(
                (F.col("pickup_count") - F.col("dropoff_count")) / F.col("total_flow"),
                4,
            ),
        )
        .orderBy("service_day", "zone_id")
    )


def build_airport_flow_daily(
    zone_flow_df: DataFrame,
) -> DataFrame:
    """
    Build daily airport passenger-flow metrics from the enriched
    zone flow imbalance dataset.

    Grain:
        One row per service_day x airport_code.
    """

    airport_code = (
        F.when(F.col("zone") == "JFK Airport", F.lit("JFK"))
        .when(F.col("zone") == "LaGuardia Airport", F.lit("LGA"))
        .when(F.col("zone") == "Newark Airport", F.lit("EWR"))
    )

    return (
        zone_flow_df.filter(F.col("zone").isin(list(AIRPORT_ZONE_CODES.keys())))
        .withColumn("airport_code", airport_code)
        .withColumnRenamed("zone", "airport_name")
        .select(
            "service_day",
            "airport_code",
            "airport_name",
            "borough",
            "pickup_count",
            "dropoff_count",
            "total_flow",
            "flow_imbalance",
        )
        .orderBy("service_day", "airport_code")
    )


def local_trip_duration_minutes():
    """
    Calculate wall-clock duration from NYC local timestamps.

    This is not guaranteed to equal actual elapsed time
    across daylight-saving transitions.
    """
    duration = F.col("tpep_dropoff_datetime") - F.col("tpep_pickup_datetime")

    return (
        F.extract(F.lit("DAY"), duration) * 1440.0
        + F.extract(F.lit("HOUR"), duration) * 60.0
        + F.extract(F.lit("MINUTE"), duration)
        + F.extract(F.lit("SECOND"), duration) / 60.0
    )


def build_airport_economics_daily(
    pickup_df: DataFrame,
    dropoff_df: DataFrame,
    spark: SparkSession,
) -> DataFrame:
    """
    Build daily airport economics by airport and trip direction.

    Grain:
        One row per service_day x airport_code x direction.
    """

    airport_lookup = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(TAXI_ZONE_LOOKUP)
        .filter(F.col("Zone").isin(list(AIRPORT_ZONE_CODES.keys())))
        .select(
            F.col("LocationID").cast("long").alias("zone_id"),
            F.col("Zone").alias("airport_name"),
        )
        .withColumn(
            "airport_code",
            F.when(
                F.col("airport_name") == "JFK Airport",
                F.lit("JFK"),
            )
            .when(
                F.col("airport_name") == "LaGuardia Airport",
                F.lit("LGA"),
            )
            .when(
                F.col("airport_name") == "Newark Airport",
                F.lit("EWR"),
            ),
        )
    )

    def add_trip_duration(
        source_df: DataFrame,
    ) -> DataFrame:
        return source_df.withColumn(
            "trip_duration_minutes",
            local_trip_duration_minutes(),
        ).filter(F.col("trip_duration_minutes") > 0)

    departure_base = add_trip_duration(pickup_df)

    arrival_base = add_trip_duration(dropoff_df)

    departures = (
        departure_base.join(
            F.broadcast(
                airport_lookup.select(
                    F.col("zone_id").alias("pulocationid"),
                    "airport_code",
                    "airport_name",
                )
            ),
            on="pulocationid",
            how="inner",
        )
        .withColumn(
            "service_day",
            F.to_date("tpep_pickup_datetime"),
        )
        .withColumn("direction", F.lit("DEPARTURE"))
    )

    arrivals = (
        arrival_base.join(
            F.broadcast(
                airport_lookup.select(
                    F.col("zone_id").alias("dolocationid"),
                    "airport_code",
                    "airport_name",
                )
            ),
            on="dolocationid",
            how="inner",
        )
        .withColumn(
            "service_day",
            F.to_date("tpep_dropoff_datetime"),
        )
        .withColumn("direction", F.lit("ARRIVAL"))
    )

    airport_trips = departures.unionByName(
        arrivals,
        allowMissingColumns=True,
    )

    # EWR departures are excluded from airport economics.
    # NYC yellow taxis are not permitted to pick up passengers
    # at Newark Airport, and observed pickup records contain
    # substantial anomalous / non-representative trip patterns.
    airport_trips = airport_trips.filter(
        ~((F.col("airport_code") == "EWR") & (F.col("direction") == "DEPARTURE"))
    )

    return (
        airport_trips.groupBy(
            "service_day",
            "airport_code",
            "airport_name",
            "direction",
        )
        .agg(
            F.count("*").alias("trip_count"),
            F.round(F.sum("total_amount"), 2).alias("gross_amount"),
            F.round(F.avg("total_amount"), 2).alias("avg_total_amount"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare_amount"),
            F.round(F.avg("trip_distance"), 2).alias("avg_trip_distance"),
            F.round(
                F.avg("trip_duration_minutes"),
                2,
            ).alias("avg_duration_minutes"),
            F.round(
                F.sum("total_amount") / (F.sum("trip_duration_minutes") / 60.0),
                2,
            ).alias("gross_amount_per_occupied_hour"),
        )
        .orderBy(
            "service_day",
            "airport_code",
            "direction",
        )
    )


def build_od_corridor_daily(
    df: DataFrame,
    spark: SparkSession,
) -> DataFrame:
    """
    Build daily directional origin-destination corridor metrics.

    Grain:
        One row per
        service_day x pickup_zone_id x dropoff_zone_id.

    Corridor semantics:
        pickup zone -> dropoff zone

    The reverse direction is a different corridor.
    """

    base = (
        df.withColumn(
            "service_day",
            F.to_date("tpep_pickup_datetime"),
        )
        .withColumn(
            "trip_duration_minutes",
            local_trip_duration_minutes(),
        )
        .filter((F.col("trip_duration_minutes") > 0) & (F.col("trip_distance") > 0))
        .withColumn(
            "trip_duration_per_mile",
            F.col("trip_duration_minutes") / F.col("trip_distance"),
        )
    )

    corridor = base.groupBy(
        "service_day",
        F.col("pulocationid").alias("pickup_zone_id"),
        F.col("dolocationid").alias("dropoff_zone_id"),
    ).agg(
        F.count("*").alias("trip_count"),
        F.round(
            F.sum("total_amount"),
            2,
        ).alias("gross_amount"),
        F.round(
            F.avg("total_amount"),
            2,
        ).alias("avg_total_amount"),
        F.round(
            F.avg("fare_amount"),
            2,
        ).alias("avg_fare_amount"),
        F.round(
            F.avg("trip_distance"),
            2,
        ).alias("avg_trip_distance"),
        F.round(
            F.avg("trip_duration_minutes"),
            2,
        ).alias("avg_duration_minutes"),
        F.round(
            F.percentile_approx(
                "trip_duration_minutes",
                0.5,
                10000,
            ),
            2,
        ).alias("median_duration_minutes"),
        F.round(
            F.percentile_approx(
                "trip_duration_minutes",
                0.9,
                10000,
            ),
            2,
        ).alias("p90_duration_minutes"),
        F.round(
            F.sum("total_amount") / (F.sum("trip_duration_minutes") / 60.0),
            2,
        ).alias("gross_amount_per_occupied_hour"),
        F.round(
            F.percentile_approx(
                "trip_duration_per_mile",
                0.5,
                10000,
            ),
            2,
        ).alias("median_duration_per_mile"),
        F.round(
            F.percentile_approx(
                "trip_duration_per_mile",
                0.9,
                10000,
            ),
            2,
        ).alias("p90_duration_per_mile"),
    )

    zone_lookup = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(TAXI_ZONE_LOOKUP)
        .select(
            F.col("LocationID").cast("long").alias("zone_id"),
            F.col("Borough").alias("borough"),
            F.col("Zone").alias("zone"),
        )
    )

    pickup_lookup = zone_lookup.select(
        F.col("zone_id").alias("pickup_zone_id"),
        F.col("borough").alias("pickup_borough"),
        F.col("zone").alias("pickup_zone"),
    )

    dropoff_lookup = zone_lookup.select(
        F.col("zone_id").alias("dropoff_zone_id"),
        F.col("borough").alias("dropoff_borough"),
        F.col("zone").alias("dropoff_zone"),
    )

    return (
        corridor.join(
            F.broadcast(pickup_lookup),
            on="pickup_zone_id",
            how="left",
        )
        .join(
            F.broadcast(dropoff_lookup),
            on="dropoff_zone_id",
            how="left",
        )
        .select(
            "service_day",
            "pickup_zone_id",
            "dropoff_zone_id",
            "pickup_borough",
            "pickup_zone",
            "dropoff_borough",
            "dropoff_zone",
            "trip_count",
            "gross_amount",
            "avg_total_amount",
            "avg_fare_amount",
            "avg_trip_distance",
            "avg_duration_minutes",
            "median_duration_minutes",
            "p90_duration_minutes",
            "gross_amount_per_occupied_hour",
            "median_duration_per_mile",
            "p90_duration_per_mile",
        )
        .orderBy(
            "service_day",
            "pickup_zone_id",
            "dropoff_zone_id",
        )
    )


def enrich_with_taxi_zone(
    df: DataFrame,
    spark: SparkSession,
) -> DataFrame:
    """
    Enrich a zone-level DataFrame with the official NYC TLC
    taxi-zone dimension.

    The lookup is intentionally broadcast because it is a very
    small reference dataset compared with the trip fact data.
    """

    zone_lookup = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(TAXI_ZONE_LOOKUP)
        .select(
            F.col("LocationID").cast("long").alias("zone_id"),
            F.col("Borough").alias("borough"),
            F.col("Zone").alias("zone"),
            F.col("service_zone"),
        )
    )

    return (
        df.join(
            F.broadcast(zone_lookup),
            on="zone_id",
            how="left",
        )
        .select(
            "service_day",
            "zone_id",
            "borough",
            "zone",
            "service_zone",
            "pickup_count",
            "dropoff_count",
            "total_flow",
            "flow_imbalance",
        )
        .orderBy("service_day", "zone_id")
    )


# ---------- Export Gold → BigQuery (3 tables) ----------
def _bq_table_ref(project_id: str, dataset_id: str, table_name: str) -> str:
    return f"{project_id}.{dataset_id}.{table_name}"


def _export_delta_to_bq(delta_path: str, table_ref: str):
    from google.cloud import bigquery

    spark = get_spark("Export Delta -> BigQuery")
    df = spark.read.format("delta").load(delta_path)
    pdf = df.toPandas()

    client = get_bigquery_client()
    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        autodetect=True,
    )
    logger.info(f"[Export] Uploading {delta_path} → {table_ref} ...")
    job = client.load_table_from_dataframe(pdf, table_ref, job_config=job_config)
    job.result()
    logger.info(f"[Export] Upload complete: {table_ref}")


def export_gold_to_bigquery():
    """
    Backward-compatible: export ONLY hourly summary to BigQuery.
    Table name comes from config.SUMMARY_TABLE_NAME (legacy).
    """
    project_id = getattr(config, "PROJECT_ID", None)
    dataset_id = getattr(config, "DATASET_ID", None)
    table_name = getattr(config, "SUMMARY_TABLE_NAME", None)  # legacy key

    if not (project_id and dataset_id and table_name):
        raise RuntimeError(
            "PROJECT_ID/DATASET_ID/SUMMARY_TABLE_NAME must be set in config.py"
        )

    table_ref = _bq_table_ref(project_id, dataset_id, table_name)
    _export_delta_to_bq(GOLD_SUMMARY_HOURLY, table_ref)
    return table_ref


def export_all_gold_to_bigquery():
    """
    Export 3 Gold tables to BigQuery:
      - hourly summary                → SUMMARY_TABLE_NAME (legacy) or 'trip_summary_hourly'
      - zone_summary_pickup_daily     → ZONE_PICKUP_SUMMARY_TABLE_NAME or default name
      - zone_summary_dropoff_daily    → ZONE_DROPOFF_SUMMARY_TABLE_NAME or default name
    """
    project_id = getattr(config, "PROJECT_ID", None)
    dataset_id = getattr(config, "DATASET_ID", None)

    if not (project_id and dataset_id):
        raise RuntimeError("PROJECT_ID and DATASET_ID must be set in config.py")

    # Get the table name (use names from config if it does have, otherwise by default)
    hourly_tbl = getattr(config, "SUMMARY_TABLE_NAME", "trip_summary_hourly")
    pickup_tbl = getattr(
        config, "ZONE_PICKUP_SUMMARY_TABLE_NAME", "zone_summary_pickup_daily"
    )
    dropoff_tbl = getattr(
        config, "ZONE_DROPOFF_SUMMARY_TABLE_NAME", "zone_summary_dropoff_daily"
    )

    # Delta → BQ
    _export_delta_to_bq(
        GOLD_SUMMARY_HOURLY, _bq_table_ref(project_id, dataset_id, hourly_tbl)
    )
    _export_delta_to_bq(
        GOLD_ZONE_PICKUP_DAILY, _bq_table_ref(project_id, dataset_id, pickup_tbl)
    )
    _export_delta_to_bq(
        GOLD_ZONE_DROPOFF_DAILY, _bq_table_ref(project_id, dataset_id, dropoff_tbl)
    )

    return {
        "hourly": _bq_table_ref(project_id, dataset_id, hourly_tbl),
        "pickup": _bq_table_ref(project_id, dataset_id, pickup_tbl),
        "dropoff": _bq_table_ref(project_id, dataset_id, dropoff_tbl),
    }


# ---------- Airflow-friendly callables ----------


def bronze_task(
    execution_contract: dict,
    raw_references: list[dict] | None = None,
    s3_client=None,
    **_,
):
    """Run Bronze using versioned S3 raw references."""

    write_scope = execution_contract.get("write_scope")

    if write_scope != "FULL_TABLE_OVERWRITE":
        raise ValueError("Bronze does not support " f"write_scope={write_scope!r} yet")

    if not raw_references:
        raise ValueError("Bronze requires versioned S3 raw references")

    raw_file_months = list(execution_contract["read_scope"]["raw_file_months"])

    logger.info("[Bronze] S3 versioned input " f"raw_file_months={raw_file_months}")

    return write_bronze(
        raw_file_months=raw_file_months,
        raw_references=raw_references,
        **({"s3_client": s3_client} if s3_client is not None else {}),
    )


def silver_task(
    execution_contract: dict,
    **_,
):
    write_scope = execution_contract.get("write_scope")

    if write_scope != "FULL_TABLE_OVERWRITE":
        raise ValueError("Silver does not support " f"write_scope={write_scope!r} yet")

    return write_silver()


def gold_task(
    execution_contract: dict,
    release_spec: dict | None = None,
    **_,
):
    candidate_root = None

    if release_spec is not None:
        if execution_contract.get("mode") != "CONFIGURED_FULL_REFRESH":
            raise ValueError("Candidate routing supports configured full refresh only")

        if not isinstance(release_spec, dict):
            raise ValueError("release_spec must be a dictionary")

        candidate_root = release_spec["candidate_root"]

    return write_gold(
        execution_contract=execution_contract,
        candidate_root=candidate_root,
    )


def publish_gold_task(
    execution_contract: dict,
    release_spec: dict,
    **_,
):
    """Validate the six candidate tables, then activate the manifest."""

    if (
        execution_contract.get("mode") != "CONFIGURED_FULL_REFRESH"
        or execution_contract.get("write_scope") != "FULL_TABLE_OVERWRITE"
    ):
        raise ValueError("Gold publication requires configured full refresh")

    if not isinstance(release_spec, dict):
        raise ValueError("Missing Gold release specification")

    from scripts.gold_publication import activate_gold_release

    spark = get_spark("NYC Gold Candidate Publication")

    return activate_gold_release(
        spark,
        release_id=release_spec["release_id"],
        candidate_root=release_spec["candidate_root"],
        active_manifest=release_spec["active_manifest"],
        execution_contract=execution_contract,
    )


def quality_task(
    execution_contract: dict,
    **_,
):
    """
    Validate all six Gold Delta tables before export.
    """
    from scripts.gold_quality_gate import (
        validate_all_gold_tables,
    )

    spark = get_spark("NYC Gold Quality Gate")

    table_paths = {
        "trip_summary_hourly": GOLD_SUMMARY_HOURLY,
        "zone_summary_pickup_daily": GOLD_ZONE_PICKUP_DAILY,
        "zone_summary_dropoff_daily": GOLD_ZONE_DROPOFF_DAILY,
        "flow_imbalance_daily": GOLD_FLOW_IMBALANCE_DAILY,
        "airport_economics_daily": GOLD_AIRPORT_ECONOMICS_DAILY,
        "od_corridor_daily": GOLD_OD_CORRIDOR_DAILY,
    }

    validate_all_gold_tables(
        spark=spark,
        table_paths=table_paths,
        execution_contract=execution_contract,
    )

    logger.info("[QualityGate] All six Gold tables passed")


def export_bq_all_task(**_):
    return export_all_gold_to_bigquery()


if __name__ == "__main__":
    contract = build_current_execution_contract(
        config.SETTINGS,
        dag_run_conf={},
    )

    write_bronze(
        raw_file_months=contract["read_scope"]["raw_file_months"],
    )

    write_silver()

    write_gold(
        execution_contract=contract,
    )

    export_gold_to_bigquery()
