"""Tests for src/features.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    add_returns,
    add_rsi,
    add_moving_averages,
    add_lag_features,
    add_cross_asset,
    build_feature_matrix,
)


def _make_stock(n: int = 200, start_price: float = 100.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = start_price * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    dates = pd.bdate_range("2020-01-02", periods=n)
    return pd.DataFrame({
        "date": dates,
        "open": prices * 0.999,
        "high": prices * 1.005,
        "low": prices * 0.995,
        "close": prices,
        "adj_close": prices,
        "volume": rng.integers(1_000_000, 10_000_000, n).astype(float),
    })


def _make_context(n: int = 200, start_price: float = 300.0, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = start_price * np.cumprod(1 + rng.normal(0.0003, 0.008, n))
    dates = pd.bdate_range("2020-01-02", periods=n)
    df = pd.DataFrame({"date": dates, "adj_close": prices})
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = prices
    return df


class TestAddRsi:
    def test_bounded(self):
        df = _make_stock()
        out = add_rsi(df)
        assert out["rsi"].between(0, 100).all(), "RSI must be in [0, 100]"

    def test_no_nan_after_warmup(self):
        df = _make_stock(n=200)
        out = add_rsi(df, window=14)
        # After warm-up, NaNs should be filled with 50
        assert out["rsi"].isna().sum() == 0

    def test_column_added(self):
        df = _make_stock()
        out = add_rsi(df)
        assert "rsi" in out.columns


class TestAddLagFeatures:
    def test_nan_pattern(self):
        df = _make_stock()
        df = add_returns(df)
        lags = (1, 5, 10, 30)
        out = add_lag_features(df, target_col="log_return", lags=lags)
        # log_return itself is NaN at row 0, so lag_k is NaN for the first k+1 rows.
        # After that it should be non-NaN.
        for k in lags:
            col = f"lag_{k}"
            assert col in out.columns
            nan_count = int(out[col].isna().sum())
            # At minimum k leading NaNs (up to k+1 due to source column NaN)
            assert k <= nan_count <= k + 1, (
                f"lag_{k} should have {k} or {k+1} leading NaNs, got {nan_count}"
            )
            # After the NaN prefix, the rest must be non-NaN
            assert not out[col].iloc[nan_count:].isna().any(), (
                f"lag_{k} has unexpected NaNs after the leading block"
            )

    def test_values_correct(self):
        df = _make_stock(n=50)
        df = add_returns(df)
        out = add_lag_features(df, target_col="log_return", lags=(1,))
        # lag_1 at row i should equal log_return at row i-1.
        # Skip leading NaN rows (log_return is NaN at row 0, so lag_1 is NaN at rows 0-1).
        first_valid = int(out["lag_1"].first_valid_index())
        for i in range(first_valid, len(out)):
            assert abs(out["lag_1"].iloc[i] - out["log_return"].iloc[i - 1]) < 1e-12


class TestBuildFeatureMatrix:
    def test_shape_and_alignment(self):
        stock = _make_stock(n=200)
        idx = _make_context(n=200, seed=7)
        vxx = _make_context(n=200, start_price=20.0, seed=13)
        X, y = build_feature_matrix(stock, idx, vxx)

        assert len(X) == len(y), "X and y must be same length"
        assert len(X) > 0, "Must produce at least some rows"
        # Should be fewer rows than original due to NaN drop
        assert len(X) < 200

    def test_no_nan_in_X(self):
        stock = _make_stock(n=200)
        idx = _make_context(n=200, seed=7)
        vxx = _make_context(n=200, start_price=20.0, seed=13)
        X, y = build_feature_matrix(stock, idx, vxx)
        assert not X.isna().any().any(), "X must contain no NaNs after dropna"
        assert not y.isna().any(), "y must contain no NaNs"

    def test_target_is_log_return(self):
        """Target should be in a plausible range for log returns (not raw price)."""
        stock = _make_stock(n=200)
        idx = _make_context(n=200, seed=7)
        vxx = _make_context(n=200, start_price=20.0, seed=13)
        _, y = build_feature_matrix(stock, idx, vxx)
        # Log returns for a normal stock are tiny, not in the hundreds
        assert y.abs().max() < 0.5, "Target should be small log returns, not prices"
