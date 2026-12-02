import glob
import io
import os
import sys
import zipfile

import pandas as pd

PORTAL_DIR = os.environ.get("PORTAL_DIR", "data/raw/portal_zips")
API_GLOB = os.environ.get("API_GLOB", "data/raw/load/api_*.csv")
OUT = os.environ.get("OUT_FILE", "data/raw/load_all.csv")

COLS = ["operatingDay", "hourEnding", "coast", "east", "farWest", "north",
        "northC", "southern", "southC", "west", "total", "DSTFlag"]
ZONES = COLS[2:11]
KEY = ["operatingDay", "hourEnding", "DSTFlag"]

PORTAL_RENAME = {"OperDay": "operatingDay", "HourEnding": "hourEnding",
                 "COAST": "coast", "EAST": "east", "FAR_WEST": "farWest",
                 "NORTH": "north", "NORTH_C": "northC", "SOUTHERN": "southern",
                 "SOUTH_C": "southC", "WEST": "west", "TOTAL": "total",
                 "DSTFlag": "DSTFlag"}


def read_portal(folder):
    frames = []
    for outer in sorted(glob.glob(os.path.join(folder, "*.zip"))):
        with zipfile.ZipFile(outer) as zo:
            for name in zo.namelist():
                if not name.lower().endswith(".zip"):
                    continue
                with zipfile.ZipFile(io.BytesIO(zo.read(name))) as zi:
                    for member in zi.namelist():
                        if member.lower().endswith(".csv"):
                            frames.append(pd.read_csv(io.BytesIO(zi.read(member)), dtype=str))
    if not frames:
        return pd.DataFrame(columns=COLS + ["source"])
    df = pd.concat(frames, ignore_index=True).rename(columns=PORTAL_RENAME)
    df["operatingDay"] = pd.to_datetime(df["operatingDay"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    df["DSTFlag"] = df["DSTFlag"].str.strip().str.upper().isin(["Y", "TRUE"])
    df[ZONES] = df[ZONES].apply(pd.to_numeric, errors="coerce")
    df["source"] = "portal"
    return df[COLS + ["source"]]


def read_api(pattern):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(pattern))]
    if not frames:
        return pd.DataFrame(columns=COLS + ["source"])
    df = pd.concat(frames, ignore_index=True)
    df["operatingDay"] = pd.to_datetime(df["operatingDay"]).dt.strftime("%Y-%m-%d")
    df["DSTFlag"] = df["DSTFlag"].astype(str).str.strip().str.upper().isin(["Y", "TRUE"])
    df[ZONES] = df[ZONES].apply(pd.to_numeric, errors="coerce")
    df["source"] = "api"
    return df[COLS + ["source"]].drop_duplicates(KEY)


def compare_overlap(portal, api):
    m = portal.merge(api, on=KEY, suffixes=("_p", "_a"))
    if m.empty:
        print("No overlapping hours between portal and API data.")
        return
    diff = (m["total_p"] - m["total_a"]).abs()
    print(f"Overlap: {len(m)} hours, {m.operatingDay.min()} to {m.operatingDay.max()}; "
          f"max |total difference| = {diff.max():.2f} MW, hours differing by >1 MW: {(diff > 1).sum()}")


def main():
    portal, api = read_portal(PORTAL_DIR), read_api(API_GLOB)
    print(f"portal rows: {len(portal)}   api rows: {len(api)}")
    if len(portal) and len(api):
        compare_overlap(portal, api)
    allrows = pd.concat([portal, api], ignore_index=True)
    allrows = allrows.drop_duplicates(KEY, keep="last")
    allrows = allrows.sort_values(["operatingDay", "hourEnding", "DSTFlag"]).reset_index(drop=True)

    days = pd.to_datetime(allrows["operatingDay"])
    per_day = allrows.groupby("operatingDay").size()
    odd = per_day[~per_day.isin([23, 24, 25])]
    missing = pd.date_range(days.min(), days.max()).difference(pd.to_datetime(per_day.index))
    print(f"final rows: {len(allrows)}   days: {allrows.operatingDay.nunique()}   "
          f"range: {allrows.operatingDay.min()} to {allrows.operatingDay.max()}")
    print(f"missing days: {len(missing)}   days with an odd row count: {len(odd)}")
    if len(missing):
        print("  first missing:", [d.date().isoformat() for d in missing[:10]])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    allrows.to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    sys.exit(main())