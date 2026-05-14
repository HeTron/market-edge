"""Predict page — full ML pipeline + Claude explanation."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import fetch_history, fetch_context_series
from src.features import build_feature_matrix
from src.model import train_model, multi_step_forecast, forecast_to_prices, walk_forward_metrics
from src.explain import explain_prediction

st.set_page_config(page_title="Predict · Market Edge", page_icon="🤖", layout="wide")
st.title("🤖 Price Forecast")

# --- Sidebar ---
with st.sidebar:
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    horizon = st.slider("Forecast horizon (days)", min_value=1, max_value=30, value=10)

if not ticker:
    st.info("Enter a ticker in the sidebar.")
    st.stop()

run = st.button("Run Forecast", type="primary")
if not run:
    st.info("Configure ticker and horizon, then click **Run Forecast**.")
    st.stop()

# ── Pipeline ──────────────────────────────────────────────────────────────────
start = (datetime.now() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")

with st.spinner(f"Fetching {ticker} price history..."):
    stock_df = fetch_history(ticker, start=start)

with st.spinner("Fetching SPY & VXX context series..."):
    spy_df, vxx_df = fetch_context_series(start=start)

if stock_df.empty:
    st.error(f"No data for {ticker}.")
    st.stop()

with st.spinner("Engineering features..."):
    X, y = build_feature_matrix(stock_df, spy_df, vxx_df)

if len(X) < 60:
    st.error("Not enough data to train. Try a longer history or a more liquid ticker.")
    st.stop()

with st.spinner("Running walk-forward cross-validation..."):
    cv_metrics = walk_forward_metrics(X, y, n_splits=5)

with st.spinner("Training LightGBM on full history..."):
    model = train_model(X.values.tolist(), y.values.tolist())  # hashable args for cache
    # Re-train with actual DataFrames for feature names
    from lightgbm import LGBMRegressor
    from src.model import DEFAULT_PARAMS
    real_model = LGBMRegressor(**DEFAULT_PARAMS)
    real_model.fit(X, y)

with st.spinner(f"Generating {horizon}-day forecast..."):
    last_row = X.iloc[-1]
    predicted_log_returns = multi_step_forecast(real_model, last_row, n_days=horizon)
    last_price = float(stock_df["adj_close"].iloc[-1])
    predicted_prices = forecast_to_prices(last_price, predicted_log_returns)

# ── Chart ─────────────────────────────────────────────────────────────────────
history_tail = stock_df.tail(90).copy()
last_date = pd.to_datetime(history_tail["date"].iloc[-1])
forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=history_tail["date"],
        y=history_tail["adj_close"],
        mode="lines",
        name="Historical",
        line=dict(color="#FAFAFA", width=1.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=forecast_dates,
        y=predicted_prices,
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#00D4AA", width=2, dash="dash"),
        marker=dict(size=5),
    )
)

# Light confidence band: ±1 × mean_rmse reconstructed as price band
rmse_price = cv_metrics["mean_rmse"] * last_price
upper = predicted_prices * np.exp(cv_metrics["mean_rmse"] * np.arange(1, horizon + 1) ** 0.5)
lower = predicted_prices * np.exp(-cv_metrics["mean_rmse"] * np.arange(1, horizon + 1) ** 0.5)

fig.add_trace(
    go.Scatter(
        x=list(forecast_dates) + list(forecast_dates[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill="toself",
        fillcolor="rgba(0,212,170,0.1)",
        line=dict(color="rgba(0,0,0,0)"),
        name="±1σ band",
        hoverinfo="skip",
    )
)

fig.update_layout(
    title=f"{ticker} — 90-day history + {horizon}-day forecast",
    xaxis_title="Date",
    yaxis_title="Price ($)",
    template="plotly_dark",
    height=480,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig, use_container_width=True)

# ── Metrics + table ───────────────────────────────────────────────────────────
col_met, col_tbl = st.columns([1, 2])

with col_met:
    st.subheader("CV Validation Metrics")
    st.caption("Computed on held-out folds — reflects true out-of-sample error on log returns.")
    st.metric("Mean MAE", f"{cv_metrics['mean_mae']:.5f}")
    st.metric("Mean RMSE", f"{cv_metrics['mean_rmse']:.5f}")
    st.metric("Mean R²", f"{cv_metrics['mean_r2']:.4f}")

with col_tbl:
    st.subheader("Predicted Prices")
    pred_df = pd.DataFrame({
        "Date": forecast_dates.strftime("%Y-%m-%d"),
        "Predicted Price ($)": [f"{p:.2f}" for p in predicted_prices],
        "Predicted Log Return": [f"{r:.5f}" for r in predicted_log_returns],
    })
    st.dataframe(pred_df, use_container_width=True, hide_index=True)

# ── Feature importance ────────────────────────────────────────────────────────
st.subheader("Feature Importance (top 10)")
importances = pd.Series(real_model.feature_importances_, index=X.columns)
top10 = importances.nlargest(10).sort_values()
fig_fi = go.Figure(
    go.Bar(x=top10.values, y=top10.index, orientation="h", marker_color="#00D4AA")
)
fig_fi.update_layout(
    template="plotly_dark",
    height=350,
    margin=dict(l=160),
    xaxis_title="Importance",
)
st.plotly_chart(fig_fi, use_container_width=True)

# ── Claude explanation ────────────────────────────────────────────────────────
st.subheader("Claude's Analysis")
with st.spinner("Asking Claude to explain the forecast..."):
    features_snap = {col: float(last_row[col]) for col in last_row.index}
    explanation = explain_prediction(
        ticker=ticker,
        current_price=last_price,
        predicted_prices=predicted_prices.tolist(),
        features_snapshot=features_snap,
        model_metrics=cv_metrics,
    )

st.markdown(
    f"""
<div style="background:#1A1F2E;padding:1.2rem 1.5rem;border-left:4px solid #00D4AA;border-radius:4px;margin-top:0.5rem">
{explanation}
</div>
""",
    unsafe_allow_html=True,
)
