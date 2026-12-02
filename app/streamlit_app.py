"""ERCOT peak-day dashboard.

Run locally from the project root:
    streamlit run app/streamlit_app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
MONTHS = {6: "June", 7: "July", 8: "August", 9: "September"}

st.set_page_config(page_title="ERCOT Peak-Day Alerts", layout="wide")


@st.cache_data
def load():
    bt = pd.read_csv(DATA / "backtest_daily.csv", parse_dates=["day"])
    results = pd.read_csv(DATA / "results.csv")
    peaks = pd.read_csv(DATA / "monthly_peaks.csv", parse_dates=["day"])
    quality = pd.read_csv(DATA / "quality_log.csv")
    return bt, results, peaks, quality


bt, results, peaks, quality = load()
rule = results[results.approach == "Forecast-temperature rule"].set_index("alert_days_per_month")
months_tested = int(rule.months.iloc[0])
caught_3 = int(rule.loc[3, "peaks_caught"])
forecast_error = (bt.tmax_weighted_f - bt.tmax_actual_f).abs().mean()
record = peaks.loc[peaks.peak_mw.idxmax()]

# ---------------- header ----------------
st.title("Which summer days will set the Texas grid's monthly peak?")
st.write(
    "Large power users in Texas pay transmission charges based on their demand during the grid's "
    "single highest 15-minute interval in each of June, July, August and September (the 4CP "
    "intervals). Cutting load on those days lowers next year's bill. This dashboard replays "
    f"{months_tested // 4} past summers to test how well a day-ahead alert would have caught them."
)
c1, c2, c3 = st.columns(3)
c1.metric("Monthly peaks caught with 3 alert days", f"{caught_3} of {months_tested}",
          help="Alert on the 3 days per month with the highest load-weighted day-ahead forecast temperature.")
c2.metric("Day-ahead temperature forecast error", f"{forecast_error:.1f} °F",
          help="Average absolute error of the load-weighted daily maximum temperature, GFS forecast issued 24 hours ahead.")
c3.metric("All-time ERCOT peak in this data", f"{record.peak_mw / 1000:.1f} GW",
          help=f"Hourly peak on {record.day:%b %d, %Y}.")

tab_replay, tab_savings, tab_compare, tab_history, tab_quality = st.tabs(
    ["Peak-day replay", "Savings simulator", "Rule vs. model", "Peak history", "Data quality"])

# ---------------- replay ----------------
with tab_replay:
    left, right = st.columns([1, 3])
    year = left.selectbox("Summer", sorted(bt.year.unique(), reverse=True))
    n_alert = left.slider("Alert days per month", 1, 7, 3)
    yb = bt[bt.year == year].copy()
    yb["Day type"] = "Normal day"
    yb.loc[yb.rule_rank_in_month <= n_alert, "Day type"] = "Alert day"
    caught = int(((yb.is_peak_day == 1) & (yb.rule_rank_in_month <= n_alert)).sum())
    left.metric(f"Peaks caught in {year}", f"{caught} of 4")
    left.caption("Alert days are the days with the highest load-weighted forecast temperature in each month. "
                 "The black triangle marks the actual monthly peak.")
    yb["Month"] = yb.month.map(MONTHS)
    yb["Peak load (GW)"] = yb.peak_mw / 1000
    base = alt.Chart(yb).encode(x=alt.X("day:T", title=None, axis=alt.Axis(format="%b %d")))
    lo = float(yb["Peak load (GW)"].min()) - 3
    hi = float(yb["Peak load (GW)"].max()) + 3
    bars = base.mark_bar(clip=True).encode(
        y=alt.Y("Peak load (GW):Q", scale=alt.Scale(domain=[lo, hi], zero=False, nice=False)),
        color=alt.Color("Day type:N", scale=alt.Scale(domain=["Alert day", "Normal day"],
                                                      range=["#d1495b", "#c9ced6"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("day:T", title="Day"), alt.Tooltip("Peak load (GW):Q", format=".1f"),
                 alt.Tooltip("tmax_weighted_f:Q", title="Forecast max temp (°F)", format=".1f"), "Day type:N"])
    marks = base.transform_filter("datum.is_peak_day == 1").mark_point(
        shape="triangle-down", size=120, filled=True, color="black", yOffset=-12
    ).encode(y="Peak load (GW):Q")
    chart = alt.layer(bars, marks).properties(height=140, width=720).facet(
        row=alt.Row("Month:N", sort=list(MONTHS.values()), title=None)
    ).resolve_scale(x="independent")
    right.altair_chart(chart, width="stretch")

# ---------------- savings ----------------
with tab_savings:
    st.write("Estimate what the alerts are worth for one facility. Enter your own numbers; "
             "transmission rates differ by utility and change every year, so none is assumed here.")
    a, b = st.columns(2)
    rate = a.number_input("Transmission rate ($ per kW-month, from your tariff)", min_value=0.0, value=0.0, step=0.25)
    kw = a.number_input("Load you can cut on an alert day (kW)", min_value=0, value=5000, step=500)
    n = b.select_slider("Alert days per month", options=sorted(rule.index), value=3)
    cost_day = b.number_input("Cost of one curtailment day ($)", min_value=0, value=0, step=500,
                              help="Lost production, overtime, backup generation, etc.")
    catch = rule.loc[n, "peaks_caught"] / rule.loc[n, "months"]
    gross = rate * kw * 12 * catch
    cost = n * 4 * cost_day
    st.caption(f"In the replay, {n} alert days per month caught {rule.loc[n, 'peaks_caught']} of "
               f"{rule.loc[n, 'months']} monthly peaks ({catch:.0%}).")
    m1, m2, m3 = st.columns(3)
    m1.metric("Gross annual savings", f"${gross:,.0f}")
    m2.metric("Curtailment cost per year", f"${cost:,.0f}")
    m3.metric("Net annual savings", f"${gross - cost:,.0f}")
    if rate == 0:
        st.info(f"Enter your rate to see dollars. At these settings, every $1 per kW-month of "
                f"transmission rate is worth about ${kw * 12 * catch:,.0f} a year.")
    with st.expander("How this is calculated"):
        st.write("Under 4CP, your transmission charge follows your average demand during the four monthly "
                 "peak intervals. Cutting X kW on a peak day lowers that average by X/4 for each peak caught, "
                 "so the yearly saving is roughly rate × X × 12 × (share of peaks caught). This is an estimate "
                 "from a historical replay, not a quote; your tariff and metering rules decide the real bill.")

# ---------------- rule vs model ----------------
with tab_compare:
    st.write("Both approaches use only information available the day before: GFS day-ahead weather "
             "forecasts and yesterday's load. Each summer was scored with a model trained on the other years.")
    comp = results.assign(share=lambda d: d.peaks_caught / d.months)
    line = alt.Chart(comp).mark_line(point=True).encode(
        x=alt.X("alert_days_per_month:O", title="Alert days per month", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("peaks_caught:Q", title=f"Monthly peaks caught (of {months_tested})"),
        color=alt.Color("approach:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(range=["#d1495b", "#2e86ab"])),
        tooltip=["approach", "alert_days_per_month", "peaks_caught", alt.Tooltip("share:Q", format=".0%")])
    st.altair_chart(line.properties(height=320), width="stretch")
    per_year = (bt[bt.is_peak_day == 1]
                .assign(Rule=lambda d: d.rule_rank_in_month <= 3, Model=lambda d: d.model_rank_in_month <= 3)
                .groupby("year")[["Rule", "Model"]].sum().astype(int))
    per_year.index.name = "Summer"
    st.write("Peaks caught per summer with 3 alert days (out of 4):")
    st.dataframe(per_year.T, width="stretch")
    st.caption("The simple rule is the alert engine. The gradient boosting model forecasts peak load well "
               "(about 3% error) but ranked days worse in record-setting 2026, because tree models cannot "
               "predict beyond the load levels they were trained on.")

# ---------------- history ----------------
with tab_history:
    h = peaks.assign(**{"Peak (GW)": peaks.peak_mw / 1000, "Month": peaks.month.map(MONTHS)})
    hist = alt.Chart(h).mark_line(point=True).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Peak (GW):Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Month:N", sort=list(MONTHS.values()), legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("day:T", title="Day"), alt.Tooltip("Peak (GW):Q", format=".1f"), "peak_hour_ending"])
    st.altair_chart(hist.properties(height=320, title="Monthly peak load, 2018 to 2026"), width="stretch")
    hours = (h.peak_hour_ending.value_counts().sort_index()
             .rename_axis("Hour ending").reset_index(name="Monthly peaks"))
    hours["Hour ending"] = hours["Hour ending"].map(lambda x: f"{x - 1}:00 to {x}:00")
    st.altair_chart(alt.Chart(hours).mark_bar(color="#d1495b").encode(
        x=alt.X("Hour ending:N", title="Hour of the monthly peak (Texas time)", sort=None, axis=alt.Axis(labelAngle=0)),
        y="Monthly peaks:Q").properties(height=220), width="stretch")
    st.caption("Almost every monthly peak falls between 4 and 6 pm, so that is the window to cut load on an alert day.")

# ---------------- data quality ----------------
with tab_quality:
    st.write("Checks that run each time the pipeline rebuilds its cleaned tables.")
    q = quality.copy()
    q["Result"] = q.passed.map({True: "Pass", False: "Fail"})
    st.dataframe(q[["table", "check", "Result", "detail", "run_at"]], width="stretch", hide_index=True)
    st.caption("Known gap: ERCOT did not publish actual load for Dec 4, 2025 (missing from both the API "
               "and the Data Access Portal); that day is excluded rather than estimated.")

st.divider()
st.caption("Data: ERCOT (actual system load by weather zone), Open-Meteo (historical weather and GFS day-ahead "
           "forecasts). Load data is hourly, so each peak here is the highest hour of the day. Pipeline built on Databricks with PySpark and Delta Lake; models tracked in MLflow. "
           "Educational project, not billing advice.")