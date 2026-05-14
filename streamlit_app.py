"""Market Edge — home / landing page."""

import streamlit as st

st.set_page_config(
    page_title="Market Edge",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📈 Market Edge")
st.subheader("AI-powered stock forecasting with walk-forward backtesting")

st.warning(
    "⚠️ **Educational / research only — not financial advice.** "
    "Past model performance does not guarantee future results."
)

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📊 Analysis")
    st.markdown(
        "Explore any ticker with candlestick charts, fundamentals, "
        "and the latest news. Understand the stock before you model it."
    )

with col2:
    st.markdown("### 🤖 Predict")
    st.markdown(
        "Run the full ML pipeline: features → LightGBM → n-day forecast. "
        "Claude explains the prediction in plain English."
    )

with col3:
    st.markdown("### 📉 Backtest")
    st.markdown(
        "Walk-forward cross-validation + a long/flat strategy vs buy-and-hold. "
        "See real equity curves and Sharpe ratios."
    )

st.divider()

st.markdown("## How it works")
st.markdown(
    """
```
Data (Tiingo / yfinance)
  └─► Features
        RSI · SMA ratios · lag returns · cross-asset (SPY, VXX)
  └─► LightGBM Regressor
        Target: next-day log return  (no target leakage)
        Training: walk-forward TimeSeriesSplit
  └─► Multi-step Forecast
        Iterative prediction with proper lag-window shift
  └─► Price Reconstruction
        last_price × exp(cumsum(predicted_log_returns))
  └─► Claude Explanation
        Sonnet reads features + forecast → plain-English summary
  └─► Backtest Engine
        Long when predicted_return > threshold · transaction costs
        Strategy metrics vs buy-and-hold baseline
```
"""
)

st.divider()
st.caption(
    "Built by Jason Eid · "
    "[github.com/HeTron/market-edge](https://github.com/HeTron/market-edge)"
)
