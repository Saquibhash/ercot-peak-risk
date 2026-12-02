# Databricks notebook source
import mlflow
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
S = f"{CATALOG}.ercot"
ZONES = ["coast", "northC", "southC", "southern", "east", "west", "farWest", "north"]

gold = spark.table(f"{S}.gold_daily").toPandas()
gold["day"] = gold["day"].astype(str)
sl = spark.table(f"{S}.silver_load").select(*ZONES).toPandas()
wx = spark.table(f"{S}.silver_weather").toPandas()
wx["day"] = wx["day"].astype(str)
fc = (spark.read.option("header", True)
      .csv(f"/Volumes/{CATALOG}/ercot/raw/weather_forecast/forecast_cities.csv").toPandas())
fc[["tmax_fc_f", "dewpoint_max_fc_f"]] = fc[["tmax_fc_f", "dewpoint_max_fc_f"]].astype(float)

# ---------- load-weighted weather helper ----------
ZONE_CITIES = {"coast": ["Houston"], "northC": ["Dallas"], "southC": ["Austin", "SanAntonio"],
               "southern": ["CorpusChristi"], "east": ["Tyler"], "west": ["Abilene"],
               "farWest": ["Midland"], "north": ["WichitaFalls"]}
share = sl[list(ZONE_CITIES)].mean()
share = share / share.sum()

def weighted(df, col):
    piv = df.pivot(index="day", columns="city", values=col)
    return sum(share[z] * piv[c].mean(axis=1) for z, c in ZONE_CITIES.items())

# actual weather features (what the model trains on)
act = pd.DataFrame({"tmax_weighted_f": weighted(wx, "tmax_f"),
                    "dewpoint_weighted_f": weighted(wx, "dewpoint_max_f")}).reset_index()
data = gold.merge(act, on="day", how="left")
data[["dow", "is_weekend", "day_of_year"]] = data[["dow", "is_weekend", "day_of_year"]].astype("float64")

# day-ahead forecast versions of the same weather features
fcw = pd.DataFrame({"tmax_weighted_f": weighted(fc, "tmax_fc_f"),
                    "dewpoint_weighted_f": weighted(fc, "dewpoint_max_fc_f"),
                    "tmax_hottest_f": fc.groupby("day").tmax_fc_f.max()}).reset_index()

FEATURES = ["tmax_weighted_f", "dewpoint_weighted_f", "tmax_hottest_f", "dow", "is_weekend",
            "day_of_year", "tmax_lag1", "peak_lag1", "peak_roll7", "peak_max14"]
WEATHER_COLS = ["tmax_weighted_f", "dewpoint_weighted_f", "tmax_hottest_f"]

def catch_rate(df, score, n):
    hits = []
    for _, m in df.groupby(["year", "month"]):
        m = m.dropna(subset=[score])
        hits.append(int(m.nlargest(n, score).is_peak_day.max() == 1))
    return float(np.mean(hits))

test_years = sorted(set(pd.to_datetime(fcw.day).dt.year) & set(data.year))
rows, preds = [], []
with mlflow.start_run(run_name="gb_day_ahead_forecast_test"):
    mlflow.log_params({"model": "gradient_boosting", "features": ",".join(FEATURES),
                       "train_weather": "actual", "test_weather": "GFS day-ahead forecast",
                       "test_years": ",".join(map(str, test_years))})
    for yr in test_years:
        train = data[data.year != yr]
        test_actual = data[(data.year == yr) & data.month.between(6, 9)].copy()
        test_fc = test_actual.drop(columns=WEATHER_COLS).merge(fcw, on="day", how="inner")
        m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=400, random_state=0)
        m.fit(train[FEATURES], train.peak_mw)
        test_fc["pred_fc"] = m.predict(test_fc[FEATURES])
        test_fc = test_fc.merge(test_actual[["day", "tmax_weighted_f"]].rename(columns={"tmax_weighted_f": "tmax_actual_f"}), on="day")
        preds.append(test_fc)
    p = pd.concat(preds)
    for n in (3, 5, 7):
        rows.append(("model, forecast weather", n, catch_rate(p, "pred_fc", n)))
        rows.append(("hottest days, forecast temperature", n, catch_rate(p, "tmax_weighted_f", n)))
        rows.append(("hottest days, actual temperature (cheat)", n, catch_rate(p, "tmax_actual_f", n)))
        rows.append(("persistence: yesterday's peak", n, catch_rate(p, "peak_lag1", n)))
    mape = float(np.mean(np.abs(p.pred_fc - p.peak_mw) / p.peak_mw))
    fc_err = float(np.mean(np.abs(p.tmax_weighted_f - p.tmax_actual_f)))
    mlflow.log_metrics({"summer_mape_forecast": mape, "forecast_tmax_abs_error_f": fc_err,
                        **{f"catch_rate_top{n}": r for (name, n, r) in rows if name.startswith("model")}})

res = pd.DataFrame(rows, columns=["approach", "alert_days", "catch_rate"])
table = res.pivot(index="approach", columns="alert_days", values="catch_rate").round(2)
print(f"test summers: {test_years} ({p.groupby(['year', 'month']).ngroups} months)")
print(f"day-ahead forecast error, weighted max temperature: {fc_err:.1f} F on average")
print(f"model error on peak MW with forecast weather: {mape:.3f}")
display(table)

spark.createDataFrame(p[["day", "year", "month", "peak_mw", "pred_fc", "is_peak_day"]]) \
     .write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.gold_backtest_forecast")


# which years have dew-point forecasts?
print(fc.assign(yr=fc.day.str[:4]).groupby("yr").dewpoint_max_fc_f.apply(lambda s: round(s.isna().mean(), 2)).to_dict())

def forecast_test(features, run_name):
    preds = []
    for yr in test_years:
        train = data[data.year != yr]
        test_actual = data[(data.year == yr) & data.month.between(6, 9)].copy()
        test_fc = test_actual.drop(columns=WEATHER_COLS).merge(fcw, on="day", how="inner")
        m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=400, random_state=0)
        test_fc["pred_fc"] = m.fit(train[features], train.peak_mw).predict(test_fc[features])
        preds.append(test_fc)
    p2 = pd.concat(preds)
    out = {f"top{n}": catch_rate(p2, "pred_fc", n) for n in (3, 5, 7)}
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({"features": ",".join(features), "test_weather": "GFS day-ahead forecast"})
        mlflow.log_metrics({f"catch_rate_{k}": v for k, v in out.items()})
    return p2, out

NO_DEW = [f for f in FEATURES if f != "dewpoint_weighted_f"]
TEMP_ONLY = ["tmax_weighted_f", "tmax_hottest_f", "dow", "is_weekend", "day_of_year"]
results = {}
for name, feats in [("gb_forecast_no_dewpoint", NO_DEW), ("gb_forecast_temperature_only", TEMP_ONLY)]:
    results[name], out = forecast_test(feats, name)
    print(name, {k: round(v, 2) for k, v in out.items()})

# per-year view at 3 alert days: did each approach catch the monthly peak?
pm = results["gb_forecast_no_dewpoint"]
def hits_by_year(df, score):
    return df.groupby(["year", "month"]).apply(lambda m: int(m.nlargest(3, score).is_peak_day.max() == 1)).groupby("year").sum()
display(pd.DataFrame({"forecast_temp_rule": hits_by_year(pm, "tmax_weighted_f"),
                      "model_no_dewpoint": hits_by_year(pm, "pred_fc")}).reset_index())