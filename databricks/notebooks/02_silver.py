# Databricks notebook source
from pyspark.sql import functions as F, Window

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
S = f"{CATALOG}.ercot"
spark.conf.set("spark.sql.session.timeZone", "UTC")
ZONES = ["coast", "east", "farWest", "north", "northC", "southern", "southC", "west", "total"]
KNOWN_GAP_DAYS = ["2025-12-04"]   # not published by ERCOT; see README

# ---- load: types, UTC time, dedupe ----
b = spark.table(f"{S}.bronze_load")
silver_load = (b
  .withColumn("operating_day", F.to_date("operatingDay", "yyyy-MM-dd"))
  .withColumn("hour_ending", F.substring("hourEnding", 1, 2).cast("int"))
  .withColumn("dst_repeat", F.lower(F.col("DSTFlag")).isin("true", "y"))
  .withColumn("local_start", F.expr("to_timestamp(operatingDay) + make_interval(0, 0, 0, 0, hour_ending - 1, 0, 0)"))
  .withColumn("ts_utc", F.to_utc_timestamp("local_start", "America/Chicago"))
  .withColumn("ts_utc", F.when(F.col("dst_repeat"), F.col("ts_utc") + F.expr("INTERVAL 1 HOUR"))
                         .otherwise(F.col("ts_utc")))
  .select("ts_utc", "operating_day", "hour_ending", "dst_repeat",
          *[F.col(c).cast("double").alias(c) for c in ZONES], "source", "_ingested_at"))

w = Window.partitionBy("ts_utc").orderBy(F.col("_ingested_at").desc())
silver_load = silver_load.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")
silver_load.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.silver_load")

# ---- weather: types, dedupe ----
silver_weather = (spark.table(f"{S}.bronze_weather")
  .select(F.to_date("day").alias("day"), "city",
          F.col("tmax_f").cast("double").alias("tmax_f"),
          F.col("tmean_f").cast("double").alias("tmean_f"),
          F.col("dewpoint_max_f").cast("double").alias("dewpoint_max_f"))
  .dropDuplicates(["day", "city"]))
silver_weather.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.silver_weather")

# ---- quality checks, written to a log table ----
def log_checks(table, checks):
    rows = [(table, name, bool(ok), str(detail)) for name, ok, detail in checks]
    (spark.createDataFrame(rows, "table string, check string, passed boolean, detail string")
          .withColumn("run_at", F.current_timestamp())
          .write.mode("append").saveAsTable(f"{S}.quality_log"))
    for r in rows: print(("PASS " if r[2] else "FAIL ") + r[0] + " " + r[1] + ": " + r[3])
    return all(r[2] for r in rows)

sl = spark.table(f"{S}.silver_load")
n = sl.count()
mn, mx = sl.agg(F.min("ts_utc"), F.max("ts_utc")).first()
expected = int((mx - mn).total_seconds() // 3600) + 1 - 24 * len(KNOWN_GAP_DAYS)
bad_mw = sl.filter((F.col("total") <= 0) | (F.col("total") > 120000) | F.col("total").isNull()).count()
ok_load = log_checks("silver_load", [
    ("no_duplicate_hours", sl.select("ts_utc").distinct().count() == n, f"{n} rows"),
    ("no_missing_hours", expected == n, f"expected {expected}, found {n}"),
    ("total_mw_in_range", bad_mw == 0, f"{bad_mw} rows outside 0 to 120,000 MW"),
])

sw = spark.table(f"{S}.silver_weather")
null_wx = sw.filter(F.col("tmax_f").isNull() | F.col("dewpoint_max_f").isNull()).count()
ok_wx = log_checks("silver_weather", [
    ("nine_cities", sw.select("city").distinct().count() == 9, "cities present"),
    ("no_null_weather", null_wx == 0, f"{null_wx} rows with missing values"),
])
assert ok_load and ok_wx, "A quality check failed: see the log above before moving on"

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT year(operating_day) AS yr, month(operating_day) AS mo,
# MAGIC        max_by(operating_day, total) AS peak_day, round(max(total)) AS peak_mw
# MAGIC FROM ercot.silver_load
# MAGIC WHERE month(operating_day) BETWEEN 6 AND 9
# MAGIC GROUP BY 1, 2 ORDER BY 1, 2;