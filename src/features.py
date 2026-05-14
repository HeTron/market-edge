"""Feature engineering — pure functions, no Streamlit dependencies."""

from __future__ import annotations

import numpy as np
import pandas as pd

LAG_COLS = ["lag_1", "lag_5", "lag_10", "lag_30"]


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add log_return and pct_return columns."""
    df = df.copy()
    df["log_return"] = np.log(df["adj_close"] / df["adj_close"].shift(1))
    df["pct_return"] = df["adj_close"].pct_change()
    return df


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Add RSI on adj_close. Result bounded [0, 100]."""
    df = df.copy()
    delta = df["adj_close"].diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50)
    return df


def add_moving_averages(df: pd.DataFrame, windows: tuple[int, ...] = (14, 30, 90)) -> pd.DataFrame:
    """Add SMA and price/MA ratio for each window."""
    df = df.copy()
    for w in windows:
        df[f"sma_{w}"] = df["adj_close"].rolling(w).mean()
        df[f"price_over_sma_{w}"] = df["adj_close"] / df[f"sma_{w}"]
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "log_return",
    lags: tuple[int, ...] = (1, 5, 10, 30),
) -> pd.DataFrame:
    """Add lag features of target_col. Column names: lag_1, lag_5, etc."""
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)
    return df


def add_cross_asset(
    df: pd.DataFrame,
    index_df: pd.DataFrame,
    vxx_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add cross-asset ratio and log-spread features aligned on date."""
    df = df.copy()
    idx = index_df.set_index("date")["adj_close"].rename("idx_close")
    vxx = vxx_df.set_index("date")["adj_close"].rename("vxx_close")

    df = df.set_index("date")
    df = df.join(idx, how="left").join(vxx, how="left")

    df["ratio_to_index"] = df["adj_close"] / df["idx_close"]
    df["ratio_to_vxx"] = df["adj_close"] / df["vxx_close"]
    df["log_spread_index"] = np.log(df["adj_close"]) - np.log(df["idx_close"])
    df["log_spread_vxx"] = np.log(df["adj_close"]) - np.log(df["vxx_close"])
    df["vol_adj_return"] = df["log_return"] / df["vxx_close"]

    return df.reset_index()


def build_feature_matrix(
    stock: pd.DataFrame,
    index: pd.DataFrame,
    vxx: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Compose all features. Returns (X, y) where y is next-day log return.
    X contains only information known at time t; y is the return t → t+1.
    """
    df = stock.copy()
    df = add_returns(df)
    df = add_rsi(df)
    df = add_moving_averages(df)
    df = add_lag_features(df, target_col="log_return", lags=(1, 5, 10, 30))
    df = add_cross_asset(df, index, vxx)

    # Target: next-day log return (shift -1 so row t has tomorrow's return)
    df["target"] = df["log_return"].shift(-1)

    feature_cols = [
        "rsi",
        "log_return",
        "pct_return",
        "sma_14", "sma_30", "sma_90",
        "price_over_sma_14", "price_over_sma_30", "price_over_sma_90",
        "lag_1", "lag_5", "lag_10", "lag_30",
        "ratio_to_index", "ratio_to_vxx",
        "log_spread_index", "log_spread_vxx",
        "vol_adj_return",
    ]

    df = df.dropna(subset=feature_cols + ["target"])

    X = df[feature_cols].copy()
    y = df["target"].copy()
    return X, y


FEATURE_COLS = [
    "rsi",
    "log_return",
    "pct_return",
    "sma_14", "sma_30", "sma_90",
    "price_over_sma_14", "price_over_sma_30", "price_over_sma_90",
    "lag_1", "lag_5", "lag_10", "lag_30",
    "ratio_to_index", "ratio_to_vxx",
    "log_spread_index", "log_spread_vxx",
    "vol_adj_return",
]
