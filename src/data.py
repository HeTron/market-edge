"""Stock data fetching — Tiingo primary, yfinance fallback."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

TIINGO_BASE = "https://api.tiingo.com/tiingo/daily"
DEFAULT_START = (datetime.now() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")


def _tiingo_fetch(ticker: str, start: str, end: str | None, token: str) -> pd.DataFrame:
    """Fetch from Tiingo API. Raises on non-200 or missing data."""
    headers = {"Content-Type": "application/json"}
    url = f"{TIINGO_BASE}/{ticker}/prices?startDate={start}"
    if end:
        url += f"&endDate={end}"
    url += f"&token={token}"

    resp = requests.get(url, headers=headers, timeout=15)
    if resp.status_code == 401:
        raise PermissionError("Tiingo 401 — bad or missing key")
    resp.raise_for_status()

    data = resp.json()
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Tiingo returned no records for {ticker}")

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    col_map = {
        "adjClose": "adj_close",
        "adjHigh": "adj_high",
        "adjLow": "adj_low",
        "adjOpen": "adj_open",
        "adjVolume": "adj_volume",
        "close": "close",
        "high": "high",
        "low": "low",
        "open": "open",
        "volume": "volume",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    needed = ["date", "open", "high", "low", "close", "adj_close", "volume"]
    for col in needed:
        if col not in df.columns:
            df[col] = df.get("close", float("nan"))
    return df[needed].sort_values("date").reset_index(drop=True)


def _yfinance_fetch(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    """Fetch from yfinance as fallback."""
    kwargs: dict = {"start": start}
    if end:
        kwargs["end"] = end
    raw = yf.download(ticker, progress=False, auto_adjust=True, **kwargs)
    if raw.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")

    # yfinance >=0.2.x returns MultiIndex columns when auto_adjust=True
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.reset_index()
    raw.columns = [str(c).lower().replace(" ", "_") for c in raw.columns]

    rename = {
        "date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
    }
    df = raw.rename(columns=rename)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    # With auto_adjust, close already is adjusted
    df["adj_close"] = df["close"]
    needed = ["date", "open", "high", "low", "close", "adj_close", "volume"]
    for col in needed:
        if col not in df.columns:
            df[col] = float("nan")
    return df[needed].sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=3600)
def fetch_history(
    ticker: str,
    start: str = DEFAULT_START,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch OHLCV history. Tiingo first, yfinance fallback."""
    token = os.getenv("TIINGO_API_KEY", "")
    if token:
        try:
            return _tiingo_fetch(ticker.upper(), start, end, token)
        except (PermissionError, ValueError, requests.RequestException):
            pass

    return _yfinance_fetch(ticker.upper(), start, end)


@st.cache_data(ttl=3600)
def fetch_context_series(start: str = DEFAULT_START, end: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (SPY, VXX) DataFrames for cross-asset features."""
    spy = fetch_history("SPY", start, end)
    vxx = fetch_history("VXX", start, end)
    return spy, vxx
