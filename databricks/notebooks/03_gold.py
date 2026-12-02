# Databricks notebook source
from pyspark.sql import functions as F, Window

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
S = f"{CATALOG}.ercot"

silver_load = spark.table(f"{S}.silver_load")
silver_weather = spark.table(f"{S}.silver_weather")

# one row per day: peak, average, and the hour the peak happened
daily_load = (silver_load.groupBy(F.col("operating_day").alias("day"))
  .agg(F.max("total").alias("peak_mw"), F.avg("total").alias("avg_mw"),
       F.max_by("hour_ending", "total").alias("peak_hour_ending")))

# weather across the 9 cities, plus the two biggest load centers
daily_wx = (silver_weather.groupBy("day").agg(
    F.avg("tmax_f").alias("tmax_avg_f"), F.max("tmax_f").alias("tmax_hottest_f"),
    F.avg("dewpoint_max_f").alias("dewpoint_avg_f"),
    F.max(F.when(F.col("city") == "Houston", F.col("tmax_f"))).alias("tmax_houston_f"),
    F.max(F.when(F.col("city") == "Dallas", F.col("tmax_f"))).alias("tmax_dallas_f")))

d = (daily_load.join(daily_wx, "day", "inner")
       .withColumn("day_num", F.datediff("day", F.lit("2000-01-01"))))

# date-based windows: they look back by calendar days, so a missing day stays empty instead of shifting everything
w = Window.orderBy("day_num")
def prior(col, lo, hi, fn=F.avg):
    return fn(col).over(w.rangeBetween(lo, hi))

gold = (d
  .withColumn("peak_lag1", prior("peak_mw", -1, -1, F.max))
  .withColumn("peak_lag7", prior("peak_mw", -7, -7, F.max))
  .withColumn("peak_roll7", prior("peak_mw", -7, -1))
  .withColumn("peak_max14", prior("peak_mw", -14, -1, F.max))
  .withColumn("tmax_lag1", prior("tmax_avg_f", -1, -1, F.max))
  .withColumn("year", F.year("day")).withColumn("month", F.month("day"))
  .withColumn("dow", F.dayofweek("day"))
  .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
  .withColumn("day_of_year", F.dayofyear("day")))

# label: the highest-load day of each June-September month
wm = Window.partitionBy("year", "month").orderBy(F.col("peak_mw").desc())
gold = (gold.withColumn("rank_in_month", F.row_number().over(wm))
  .withColumn("is_peak_day", F.when(F.col("month").between(6, 9) & (F.col("rank_in_month") == 1), 1).otherwise(0))
  .drop("day_num"))

gold.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.gold_daily")

g = spark.table(f"{S}.gold_daily")
print("days:", g.count(), " peak days:", g.filter("is_peak_day = 1").count())
display(g.filter("is_peak_day = 1").orderBy("day").select("day", "peak_mw", "peak_hour_ending", "tmax_avg_f", "dow"))