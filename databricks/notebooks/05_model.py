# Databricks notebook source
import mlflow
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
S = f"{CATALOG}.ercot"
pdf = spark.table(f"{S}.gold_daily").toPandas()

FEATURES = ["tmax_avg_f", "tmax_hottest_f", "dewpoint_avg_f", "tmax_houston_f", "tmax_dallas_f",
            "tmax_lag1", "peak_lag1", "peak_roll7", "peak_max14", "dow", "is_weekend", "day_of_year"]

def catch_rate(df, score, n):
    hits = []
    for _, m in df.groupby(["year", "month"]):
        m = m.dropna(subset=[score])
        hits.append(int(m.nlargest(n, score).is_peak_day.max() == 1))
    return float(np.mean(hits))

MODELS = {
    "ridge": lambda: make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0)),
    "gradient_boosting": lambda: HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05,
                                                              max_iter=400, random_state=0),
}

data = pdf.dropna(subset=["peak_mw"]).copy()
summer_years = sorted(data[data.month.between(6, 9)].year.unique())
all_preds, rows = [], []
for name, make in MODELS.items():
    with mlflow.start_run(run_name=f"{name}_leave_one_summer_out"):
        mlflow.log_params({"model": name, "features": ",".join(FEATURES), "validation": "leave-one-summer-out"})
        preds = []
        for yr in summer_years:
            train = data[data.year != yr]
            test = data[(data.year == yr) & data.month.between(6, 9)].copy()
            model = make().fit(train[FEATURES], train.peak_mw)
            test["pred_mw"] = model.predict(test[FEATURES])
            test["model"] = name
            preds.append(test)
        p = pd.concat(preds)
        mape = float(np.mean(np.abs(p.pred_mw - p.peak_mw) / p.peak_mw))
        metrics = {"summer_mape": mape, **{f"catch_rate_top{n}": catch_rate(p, "pred_mw", n) for n in (3, 5, 7)}}
        mlflow.log_metrics(metrics)
        final = make().fit(data[FEATURES], data.peak_mw)
        mlflow.sklearn.log_model(final, "model", input_example=data[FEATURES].head(3))
        for n in (3, 5, 7):
            rows.append((f"model: {name}", n, metrics[f"catch_rate_top{n}"], len(summer_years) * 4))
        print(name, {k: round(v, 3) for k, v in metrics.items()})
        all_preds.append(p)

# save the predictions and a combined results table (baselines + models) for the dashboard
backtest = pd.concat(all_preds)[["day", "year", "month", "peak_mw", "pred_mw", "is_peak_day", "model"]]
spark.createDataFrame(backtest).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.gold_backtest")

baselines = spark.table(f"{S}.gold_baselines").toPandas()
results = pd.concat([baselines, pd.DataFrame(rows, columns=baselines.columns)], ignore_index=True)
spark.createDataFrame(results).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.gold_results")
display(results.pivot_table(index="baseline", columns="alert_days_per_month", values="catch_rate").round(2))

# --- load-weighted weather: each city weighted by its ERCOT zone's average share of load ---
sl = spark.table(f"{S}.silver_load").toPandas()
wx = spark.table(f"{S}.silver_weather").toPandas()

ZONE_CITIES = {"coast": ["Houston"], "northC": ["Dallas"], "southC": ["Austin", "SanAntonio"],
               "southern": ["CorpusChristi"], "east": ["Tyler"], "west": ["Abilene"],
               "farWest": ["Midland"], "north": ["WichitaFalls"]}
share = sl[list(ZONE_CITIES)].mean()
share = share / share.sum()
print("zone load shares:", share.round(3).to_dict())

def weighted(col):
    piv = wx.pivot(index="day", columns="city", values=col)
    return sum(share[z] * piv[c].mean(axis=1) for z, c in ZONE_CITIES.items())

wtd = pd.DataFrame({"tmax_weighted_f": weighted("tmax_f"), "dewpoint_weighted_f": weighted("dewpoint_max_f")})
wtd.index.name = "day"
wtd = wtd.reset_index()
pdf = pdf.drop(columns=[c for c in wtd.columns if c != "day" and c in pdf.columns]).merge(wtd, on="day", how="left")

# --- fair baseline on the same weighted temperature ---
summer = pdf[pdf.month.between(6, 9)]
for n in (3, 5, 7):
    print(f"baseline hottest weighted temperature, top{n}:", round(catch_rate(summer, "tmax_weighted_f", n), 3))

# --- experiments: same model, three feature sets, each logged to MLflow ---
FEATURE_SETS = {
    "weather_only": ["tmax_weighted_f", "dewpoint_weighted_f", "tmax_hottest_f", "dow", "is_weekend", "day_of_year"],
    "weather_plus_recent_load": ["tmax_weighted_f", "dewpoint_weighted_f", "tmax_hottest_f", "dow", "is_weekend",
                                 "day_of_year", "tmax_lag1", "peak_lag1", "peak_roll7", "peak_max14"],
    "all_features": FEATURES + ["tmax_weighted_f", "dewpoint_weighted_f"],
}
data = pdf.dropna(subset=["peak_mw"]).copy()
data[["dow", "is_weekend", "day_of_year"]] = data[["dow", "is_weekend", "day_of_year"]].astype("float64")
summer_years = sorted(data[data.month.between(6, 9)].year.unique())
exp_rows = []
for fs_name, feats in FEATURE_SETS.items():
    with mlflow.start_run(run_name=f"gb_{fs_name}"):
        mlflow.log_params({"model": "gradient_boosting", "feature_set": fs_name, "features": ",".join(feats)})
        preds = []
        for yr in summer_years:
            train = data[data.year != yr]
            test = data[(data.year == yr) & data.month.between(6, 9)].copy()
            m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=400, random_state=0)
            test["pred_mw"] = m.fit(train[feats], train.peak_mw).predict(test[feats])
            preds.append(test)
        p = pd.concat(preds)
        metrics = {"summer_mape": float(np.mean(np.abs(p.pred_mw - p.peak_mw) / p.peak_mw)),
                   **{f"catch_rate_top{n}": catch_rate(p, "pred_mw", n) for n in (3, 5, 7)}}
        mlflow.log_metrics(metrics)
        exp_rows.append({"feature_set": fs_name, **{k: round(v, 3) for k, v in metrics.items()}})
display(pd.DataFrame(exp_rows))