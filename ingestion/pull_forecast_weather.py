import os
import sys
import time

import pandas as pd
import requests

YEARS = range(2021, 2027)            # GFS day-ahead archive starts March 2021
CACHE = os.environ.get("CACHE_DIR", "data/raw/weather_forecast/cache")
OUT = os.environ.get("OUT_FILE", "data/raw/weather_forecast/forecast_cities.csv")
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

CITIES = {
    "Houston": (29.76, -95.37), "Dallas": (32.78, -96.80), "Austin": (30.27, -97.74),
    "SanAntonio": (29.42, -98.49), "CorpusChristi": (27.80, -97.40), "Tyler": (32.35, -95.30),
    "Abilene": (32.45, -99.73), "Midland": (31.99, -102.08), "WichitaFalls": (33.91, -98.49),
}


def fetch(lat, lon, start, end, tries=5):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": "temperature_2m_previous_day1,dew_point_2m_previous_day1",
              "models": "gfs_seamless", "temperature_unit": "fahrenheit", "timezone": "GMT"}
    for attempt in range(tries):
        r = requests.get(URL, params=params, timeout=90)
        if r.status_code == 200:
            break
        wait = 20 * (attempt + 1)
        print(f"  HTTP {r.status_code}, waiting {wait}s ({attempt + 1}/{tries})")
        time.sleep(wait)
    else:
        r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    # times come back in UTC; convert to Texas time ourselves so daylight saving is handled correctly
    h["local"] = pd.to_datetime(h["time"]).dt.tz_localize("UTC").dt.tz_convert("America/Chicago")
    h["day"] = h["local"].dt.strftime("%Y-%m-%d")
    daily = h.groupby("day").agg(
        tmax_fc_f=("temperature_2m_previous_day1", "max"),
        dewpoint_max_fc_f=("dew_point_2m_previous_day1", "max"),
        hours=("temperature_2m_previous_day1", "count")).reset_index()
    return daily[(daily.day >= start) & (daily.day <= end)]


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        for year in YEARS:
            path = os.path.join(CACHE, f"{city}_{year}.csv")
            if os.path.exists(path):
                continue
            print(f"{city} {year} ...")
            # ask one day either side so every local day gets all 24 hours
            raw = fetch(lat, lon, f"{year}-05-31", f"{year}-10-01")
            df = raw[(raw.day >= f"{year}-06-01") & (raw.day <= f"{year}-09-30")].copy()
            df["city"] = city
            df.to_csv(path, index=False)
            time.sleep(2)

    frames = [pd.read_csv(os.path.join(CACHE, f)) for f in sorted(os.listdir(CACHE)) if f.endswith(".csv")]
    fc = pd.concat(frames, ignore_index=True).sort_values(["city", "day"])
    fc.to_csv(OUT, index=False)
    print(f"saved {OUT}: {len(fc)} rows, {fc.city.nunique()} cities, {fc.day.min()} to {fc.day.max()}")
    print("days per city:", fc.groupby("city").day.nunique().to_dict())
    print("days with fewer than 24 forecast hours:", int((fc.hours < 24).sum()))
    print("missing values:", fc[["tmax_fc_f", "dewpoint_max_fc_f"]].isna().sum().to_dict())


if __name__ == "__main__":
    sys.exit(main())