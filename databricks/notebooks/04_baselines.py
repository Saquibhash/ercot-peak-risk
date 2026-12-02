# Databricks notebook source
import numpy as np, pandas as pd

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
S = f"{CATALOG}.ercot"
pdf = spark.table(f"{S}.gold_daily").toPandas()
summer = pdf[pdf.month.between(6, 9)].copy()

def catch_rate(df, score, n):
    """Share of months whose true peak day was among the top-n days ranked by `score`."""
    hits = []
    for _, m in df.groupby(["year", "month"]):
        m = m.dropna(subset=[score])
        hits.append(int(m.nlargest(n, score).is_peak_day.max() == 1))
    return float(np.mean(hits)), len(hits)

rows = []
for score, name in [("tmax_avg_f", "hottest days (actual temperature)"),
                    ("peak_lag1", "persistence: yesterday's peak")]:
    for n in (3, 5, 7):
        rate, months = catch_rate(summer, score, n)
        rows.append((name, n, rate, months))

# same dates as last year's peak, +/- 2 days (5 alert days per month)
pk = summer[summer.is_peak_day == 1][["year", "month", "day"]]
hits = []
for _, r in pk.iterrows():
    prev = pk[(pk.year == r.year - 1) & (pk.month == r.month)]
    if prev.empty:
        continue
    target = pd.Timestamp(prev.day.iloc[0]).replace(year=int(r.year))
    hits.append(abs((pd.Timestamp(r.day) - target).days) <= 2)
rows.append(("same dates as last year (+/-2 days)", 5, float(np.mean(hits)), len(hits)))

results = pd.DataFrame(rows, columns=["baseline", "alert_days_per_month", "catch_rate", "months"])
spark.createDataFrame(results).write.mode("overwrite").saveAsTable(f"{S}.gold_baselines")
display(results)