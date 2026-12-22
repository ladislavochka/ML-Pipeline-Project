from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Revenue Anomaly & Forecasting", layout="wide")
st.title("Serverless Revenue Anomaly & Forecasting Pipeline")

scored_path = Path("data/processed/scored_revenue.csv")
forecast_path = Path("data/processed/forecast_revenue.csv")

if not scored_path.exists() or not forecast_path.exists():
    st.warning("Спочатку запусти пайплайн: `python -m app.main`")
    st.stop()

scored = pd.read_csv(scored_path)
forecast = pd.read_csv(forecast_path)
scored["date"] = pd.to_datetime(scored["date"])
forecast["date"] = pd.to_datetime(forecast["date"])

campaigns = ["ALL"] + sorted(scored["campaign_id"].unique().tolist())
selected_campaign = st.sidebar.selectbox("Кампанія", campaigns)

filtered = scored if selected_campaign == "ALL" else scored[scored["campaign_id"] == selected_campaign]

daily_actual = filtered.groupby("date", as_index=False)["revenue"].sum().sort_values("date")
daily_spend = filtered.groupby("date", as_index=False)["ad_spend"].sum().sort_values("date")
anomalies = filtered[filtered["is_anomaly"]]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Загальний дохід", f"${daily_actual['revenue'].sum():,.0f}")
col2.metric("Витрати на рекламу", f"${daily_spend['ad_spend'].sum():,.0f}")
col3.metric("Аномальних записів", int(len(anomalies)))
col4.metric("Прогноз (наступні дні)", f"${forecast['predicted_revenue'].sum():,.0f}")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=daily_actual["date"],
        y=daily_actual["revenue"],
        mode="lines",
        name="Фактичний дохід",
    )
)
if selected_campaign == "ALL":
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["predicted_revenue"],
            mode="lines+markers",
            name="Прогноз (Holt-Winters)",
            line={"dash": "dash"},
        )
    )
anom_daily = anomalies.groupby("date", as_index=False)["revenue"].sum()
fig.add_trace(
    go.Scatter(
        x=anom_daily["date"],
        y=anom_daily["revenue"],
        mode="markers",
        name="Аномалії",
        marker={"size": 10, "symbol": "x"},
    )
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Останні виявлені аномалії")
st.dataframe(
    anomalies[["date", "campaign_id", "revenue", "ad_spend", "roas", "anomaly_reason"]].tail(30),
    use_container_width=True,
)

if "anomaly_reason" in anomalies.columns and not anomalies.empty:
    reason_counts = anomalies["anomaly_reason"].value_counts().reset_index()
    reason_counts.columns = ["reason", "count"]
    st.plotly_chart(px.bar(reason_counts, x="reason", y="count", title="Типи аномалій"), use_container_width=True)