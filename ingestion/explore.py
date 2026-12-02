import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

LOAD = "data/raw/load_all.csv"
WEATHER = "data/raw/weather/all_cities.csv"
PNG = "docs/load_vs_temp.png"

load = pd.read_csv(LOAD)
daily = (load.groupby("operatingDay").total.max()
             .rename("peak_mw").reset_index().rename(columns={"operatingDay": "day"}))
weather = pd.read_csv(WEATHER)
wx = weather.groupby("day").agg(tmax_f=("tmax_f", "mean"),
                                dewpoint_max_f=("dewpoint_max_f", "mean")).reset_index()

m = daily.merge(wx, on="day", how="inner")
m["date"] = pd.to_datetime(m["day"])
m["year"], m["month"] = m.date.dt.year, m.date.dt.month
print(f"days with both load and weather: {len(m)} of {len(daily)} load days")

summer = m[m.month.between(6, 9)]
top = summer.loc[summer.groupby(["year", "month"]).peak_mw.idxmax()].copy()
top["weekday"] = top.date.dt.day_name()
print("\nHighest-load day of each June to September month:")
print(top[["day", "peak_mw", "tmax_f", "weekday"]].round(1).to_string(index=False))

os.makedirs(os.path.dirname(PNG), exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(summer.tmax_f, summer.peak_mw, c=summer.year, cmap="viridis", s=12)
ax.scatter(top.tmax_f, top.peak_mw, facecolors="none", edgecolors="red", s=60, label="monthly peak day")
ax.set_xlabel("Average of the nine cities' max temperature (F)")
ax.set_ylabel("Daily peak ERCOT load (MW)")
ax.set_title("Summer demand rises with heat and with the year")
fig.colorbar(sc, label="year")
ax.legend()
fig.tight_layout()
fig.savefig(PNG, dpi=150)
print("\nsaved", PNG)
plt.show()