# Which summer days will set the Texas grid's monthly peak?

**Live dashboard:** https://ercot-peak-risk-86mfjvd6ggqujtajwuzrrq.streamlit.app/

Large power users in Texas pay transmission charges based on their demand during ERCOT's four
coincident peak (4CP) intervals: the single highest 15-minute interval in each of June, July,
August and September. Cutting load on those days lowers the next year's bill. This project tests
how well a day-ahead alert can catch those days.

## Result

Scored on 24 summer months (2021-2026), using only information available the day before
(GFS day-ahead weather forecasts and yesterday's load):

| Approach | Peaks caught, 3 alert days/month | 5 alert days | 7 alert days |
| --- | --- | --- | --- |
| Rank days by load-weighted forecast temperature | **17 of 24** | 18 | 20 |
| Gradient boosting model (MLflow-tracked) | 14 of 24 | 16 | 18 |

The simple rule ships as the alert engine. The model forecasts daily peak load within 3.2%
using forecast weather, but ranked days worse in record-setting 2026 (91.1 GW on July 22):
tree models cannot predict beyond the load levels they were trained on.

## How it works

ERCOT API + 2,191 archived daily files ─┐
Open-Meteo weather (9 cities)          ─┼─> Databricks: bronze -> silver -> gold (Delta Lake)
GFS day-ahead forecasts (2021-2026)    ─┘        │  quality checks logged every run
                                                  ├─> baselines + models (scikit-learn, MLflow)
                                                  └─> export -> Streamlit dashboard

- **Ingestion (Python):** authenticated ERCOT Public API client with paging, plus 2018-2023
  history from the Data Access Portal. The 480 overlapping hours matched to 0.00 MW.
- **Bronze:** Auto Loader loads raw files incrementally; rerunning adds no duplicates.
- **Silver:** typed tables, Texas time converted to UTC (daylight-saving repeats and gaps
  handled), duplicates removed, quality checks (no duplicate or missing hours, MW range, weather
  completeness) written to a log table.
- **Gold:** one row per day with load-weighted temperature, lagged load features and the
  monthly-peak label.
- **Evaluation:** leave-one-summer-out backtests against three baselines, then a realistic test
  with archived day-ahead forecasts in place of actual weather.

## Repository

- `ingestion/` – ERCOT, weather and forecast download scripts
- `databricks/notebooks/` – bronze, silver, gold, baselines, models, forecast test, export
- `app/` – Streamlit dashboard and the small files it reads
- `docs/` – charts

## Limitations

- Load data is hourly; official 4CP uses 15-minute intervals, so peaks here are the highest hour.
- 24 test months is a small sample: one month is about 4 percentage points.
- Dew-point forecasts are missing for 2021-2023, so the forecast test uses temperature only.
- ERCOT did not publish actual load for Dec 4, 2025 (missing from the API and the portal);
  that day is excluded rather than estimated.
- The Texas PUC has been reviewing the 4CP allocation method; the approach also applies to
  general peak-day and price-spike alerts.
- Educational project, not billing advice.

## Data sources

ERCOT Public API and Data Access Portal (NP6-345-CD, actual system load by weather zone);
Open-Meteo historical weather and Previous Runs API (GFS day-ahead forecasts).