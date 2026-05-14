"""Backtest page — walk-forward CV + strategy vs buy-and-hold."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lightgbm import LGBMRegressor

from src.data import fetch_history, fetch_context_series
from src.features import build_feature_matrix
from src.backtest import walk_forward_cv, strategy_backtest
from src.model import DEFAULT_PARAMS

st.set_page_config(page_title="Backtest · Market Edge", page_icon="📉", layout="wide")
st.title("📉 Walk-Forward Backtest")

# --- Sidebar ---
with st.sidebar:
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    threshold = st.slider(
        "Long signal threshold (predicted log return)",
        min_value=-0.02,
        max_value=0.02,
        value=0.0,
        step=0.001,
        format="%.3f",
    )
    tc_bps = st.number_input("Transaction cost (bps)", min_value=0, max_value=50, value=5)
    n_splits = st.slider("CV splits", min_value=3, max_value=10, value=5)

if not ticker:
    st.info("Enter a ticker in the sidebar.")
    st.stop()

run = st.button("Run Backtest", type="primary")
if not run:
    st.info("Configure parameters, then click **Run Backtest**.")
    st.stop()

# ── Data + features ───────────────────────────────────────────────────────────
start = (datetime.now() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")

with st.spinner(f"Fetching {ticker}..."):
    stock_df = fetch_history(ticker, start=start)

with st.spinner("Fetching SPY & VXX..."):
    spy_df, vxx_df = fetch_context_series(start=start)

if stock_df.empty:
    st.error(f"No data for {ticker}.")
    st.stop()

with st.spinner("Building feature matrix..."):
    X, y = build_feature_matrix(stock_df, spy_df, vxx_df)

if len(X) < 60:
    st.error("Not enough data for backtesting.")
    st.stop()

# ── Walk-forward CV ───────────────────────────────────────────────────────────
with st.spinner(f"Running {n_splits}-fold walk-forward CV..."):
    cv_results = walk_forward_cv(X, y, n_splits=n_splits)

st.subheader("Walk-Forward Cross-Validation")
fold_df = pd.DataFrame({
    "Fold": [f"Fold {i+1}" for i in range(n_splits)],
    "MAE": [f"{v:.5f}" for v in cv_results["mae"]],
    "RMSE": [f"{v:.5f}" for v in cv_results["rmse"]],
    "R²": [f"{v:.4f}" for v in cv_results["r2"]],
})
fold_df.loc[len(fold_df)] = [
    "**Mean**",
    f"**{cv_results['mean_mae']:.5f}**",
    f"**{cv_results['mean_rmse']:.5f}**",
    f"**{cv_results['mean_r2']:.4f}**",
]
st.dataframe(fold_df, use_container_width=True, hide_index=True)

# ── Strategy backtest ─────────────────────────────────────────────────────────
with st.spinner("Running strategy backtest on full history..."):
    model = LGBMRegressor(**DEFAULT_PARAMS)
    model.fit(X, y)
    all_preds = model.predict(X)
    pred_series = pd.Series(all_preds, index=X.index)

    # Align prices to X's index
    price_series = stock_df.set_index(
        pd.RangeIndex(len(stock_df))
    )["adj_close"].iloc[: len(X)]
    price_series.index = X.index

    bt = strategy_backtest(price_series, pred_series, threshold=threshold, transaction_cost_bps=tc_bps)

# ── Equity curve ──────────────────────────────────────────────────────────────
st.subheader("Equity Curve — Strategy vs Buy & Hold")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=bt["strategy_equity"].index,
        y=bt["strategy_equity"].values,
        mode="lines",
        name="Strategy",
        line=dict(color="#00D4AA", width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=bt["buyhold_equity"].index,
        y=bt["buyhold_equity"].values,
        mode="lines",
        name="Buy & Hold",
        line=dict(color="#888888", width=1.5, dash="dot"),
    )
)
fig.add_hline(y=1.0, line_dash="dash", line_color="rgba(255,255,255,0.2)")
fig.update_layout(
    xaxis_title="Time",
    yaxis_title="Portfolio Value (start = 1.0)",
    template="plotly_dark",
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig, use_container_width=True)

# ── Metrics comparison ────────────────────────────────────────────────────────
st.subheader("Performance Metrics")

metrics_df = pd.DataFrame({
    "Metric": [
        "Total Return",
        "Annualized Return",
        "Sharpe Ratio",
        "Max Drawdown",
        "Win Rate",
        "Num Trades",
    ],
    "Strategy": [
        f"{bt['total_return']:.2%}",
        f"{bt['annualized_return']:.2%}",
        f"{bt['sharpe']:.2f}",
        f"{bt['max_drawdown']:.2%}",
        f"{bt['win_rate']:.2%}",
        str(bt["num_trades"]),
    ],
    "Buy & Hold": [
        f"{bt['bh_total_return']:.2%}",
        f"{bt['bh_annualized_return']:.2%}",
        f"{bt['bh_sharpe']:.2f}",
        f"{bt['bh_max_drawdown']:.2%}",
        "N/A",
        "N/A",
    ],
})
st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.caption(
    f"Strategy: long when predicted log return > {threshold:.3f}. "
    f"Transaction cost: {tc_bps} bps per trade. "
    f"Backtest period: {len(bt['strategy_equity'])} trading days."
)
