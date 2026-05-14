"""Analysis page — candlestick, fundamentals, news."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from src.data import fetch_history

st.set_page_config(page_title="Analysis · Market Edge", page_icon="📊", layout="wide")
st.title("📊 Stock Analysis")

# --- Sidebar ---
with st.sidebar:
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    end_dt = datetime.today()
    start_dt = end_dt - timedelta(days=2 * 365)
    start = st.date_input("Start date", value=start_dt)
    end = st.date_input("End date", value=end_dt)

if not ticker:
    st.info("Enter a ticker in the sidebar.")
    st.stop()

# --- Fetch ---
with st.spinner(f"Loading {ticker}..."):
    df = fetch_history(ticker, start=str(start), end=str(end))

if df.empty:
    st.error(f"No data returned for {ticker}.")
    st.stop()

tab_price, tab_fund, tab_news = st.tabs(["Price", "Fundamentals", "News"])

# ── Price tab ──────────────────────────────────────────────────────────────────
with tab_price:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df["date"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=ticker,
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["volume"],
            name="Volume",
            yaxis="y2",
            marker_color="rgba(0,212,170,0.3)",
        )
    )
    fig.update_layout(
        title=f"{ticker} — Price & Volume",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=550,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary stats
    close = df["adj_close"]
    log_r = (close / close.shift(1)).apply(lambda x: x).pct_change()
    annual_return = float((close.iloc[-1] / close.iloc[0]) ** (252 / max(len(df), 1)) - 1)
    std_daily = float(close.pct_change().std())
    sharpe = annual_return / (std_daily * (252 ** 0.5)) if std_daily > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last Close", f"${close.iloc[-1]:.2f}")
    m2.metric("Annual Return (est.)", f"{annual_return:.1%}")
    m3.metric("Daily Std Dev", f"{std_daily:.2%}")
    m4.metric("Sharpe (est.)", f"{sharpe:.2f}")

# ── Fundamentals tab ──────────────────────────────────────────────────────────
with tab_fund:
    with st.spinner("Loading fundamentals..."):
        yf_ticker = yf.Ticker(ticker)

    for label, attr in [
        ("Income Statement", "financials"),
        ("Balance Sheet", "balance_sheet"),
        ("Cash Flow", "cashflow"),
    ]:
        st.subheader(label)
        try:
            tbl = getattr(yf_ticker, attr)
            if tbl is not None and not tbl.empty:
                st.dataframe(tbl.style.format("{:,.0f}"), use_container_width=True)
            else:
                st.caption(f"_{label} not available for {ticker}._")
        except Exception:
            st.caption(f"_{label} unavailable._")

# ── News tab ──────────────────────────────────────────────────────────────────
with tab_news:
    with st.spinner("Loading news..."):
        try:
            yf_ticker = yf.Ticker(ticker)
            news_items = yf_ticker.news or []
        except Exception:
            news_items = []

    if not news_items:
        st.info("No news available.")
    else:
        for item in news_items[:10]:
            content = item.get("content", {})
            title = content.get("title") or item.get("title", "No title")
            publisher = content.get("provider", {}).get("displayName") or item.get("publisher", "")
            link = content.get("canonicalUrl", {}).get("url") or item.get("link", "#")
            pub_time = content.get("pubDate") or ""
            if pub_time:
                try:
                    pub_time = pd.to_datetime(pub_time).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pass
            st.markdown(f"**[{title}]({link})**  \n_{publisher}_ — {pub_time}")
            st.divider()
