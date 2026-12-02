import os
import sys
import time

import pandas as pd
import requests

START_YEAR, END_DATE = 2018, "2026-11-25"
CACHE = os.environ.get("CACHE_DIR", "data/raw/weather/cache")
OUT = os.environ.get("OUT_FILE", "data/raw/weather/all_cities.csv")
URL = "https://archive-api.open-meteo.com/v1/archive"

CITIES = {
    "Houston": (29.76, -95.37), "Dallas": (32.78, -96.80), "Austin": (30.27, -97.74),
    "SanAntonio": (29.42, -98.49), "CorpusChristi": (27.80, -97.40), "Tyler": (32.35, -95.30),
    "Abilene": (32.45, -99.73), "Midland": (31.99, -102.08), "WichitaFalls": (33.91, -98.49),
}


def fetch(lat, lon, start, end, tries=5):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": "temperature_2m_max,temperature_2m_mean",
              "hourly": "dew_point_2m",
              "temperature_unit": "fahrenheit", "timezone": "America/Chicago"}
    for attempt in range(tries):
        r = requests.get(URL, params=params, timeout=90)
        if r.status_code == 200:
            break
        wait = 20 * (attempt + 1)
        print(f"  HTTP {r.status_code}, waiting {wait}s before retry ({attempt + 1}/{tries})")
        time.sleep(wait)
    else:
        r.raise_for_status()
    j = r.json()
    daily = pd.DataFrame(j["daily"]).rename(columns={
        "time": "day", "temperature_2m_max": "tmax_f", "temperature_2m_mean": "tmean_f"})
    hourly = pd.DataFrame(j["hourly"])
    hourly["day"] = hourly["time"].str[:10]
    dew = hourly.groupby("day")["dew_point_2m"].max().rename("dewpoint_max_f").reset_index()
    return daily.merge(dew, on="day", how="left")


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    last_year = int(END_DATE[:4])
    for city, (lat, lon) in CITIES.items():
        for year in range(START_YEAR, last_year + 1):
            path = os.path.join(CACHE, f"{city}_{year}.csv")
            if os.path.exists(path):
                continue
            start = f"{year}-01-01"
            end = END_DATE if year == last_year else f"{year}-12-31"
            print(f"{city} {year} ...")
            df = fetch(lat, lon, start, end)
            df["city"] = city
            df.to_csv(path, index=False)
            time.sleep(2)          # be polite to the free service

    frames = [pd.read_csv(os.path.join(CACHE, f)) for f in sorted(os.listdir(CACHE)) if f.endswith(".csv")]
    all_w = pd.concat(frames, ignore_index=True).sort_values(["city", "day"])
    all_w.to_csv(OUT, index=False)

    expected_days = len(pd.date_range(f"{START_YEAR}-01-01", END_DATE))
    per_city = all_w.groupby("city").day.nunique()
    print(f"saved {OUT}: {len(all_w)} rows, {all_w.city.nunique()} cities, "
          f"{all_w.day.min()} to {all_w.day.max()}")
    print(f"days per city (expected {expected_days}):", per_city.to_dict())
    print("missing values:", all_w[["tmax_f", "tmean_f", "dewpoint_max_f"]].isna().sum().to_dict())


if __name__ == "__main__":
    sys.exit(main())