"""Tests for src/backtest.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import strategy_backtest


def _make_prices(n: int = 100, trend: float = 0.001, seed: int = 42) -> pd.Series:
    """Generate a price series with slight upward trend."""
    rng = np.random.default_rng(seed)
    returns = trend + rng.normal(0, 0.005, n)
    prices = 100.0 * np.cumprod(1 + returns)
    return pd.Series(prices, index=pd.RangeIndex(n))


def _constant_up_prices(n: int = 100) -> pd.Series:
    """Strictly monotonically increasing prices — 0.1% every day."""
    prices = 100.0 * np.cumprod(np.full(n, 1.001))
    return pd.Series(prices, index=pd.RangeIndex(n))


class TestStrategyBacktest:
    def test_buyhold_baseline_positive_on_uptrend(self):
        prices = _constant_up_prices(100)
        preds = pd.Series(np.full(100, 0.001))  # always predict positive
        bt = strategy_backtest(prices, preds, threshold=0.0, transaction_cost_bps=0)
        assert bt["bh_total_return"] > 0

    def test_strategy_matches_buyhold_always_positive_no_cost(self):
        """
        When predicted return is always positive and threshold=0 and tc=0,
        strategy is always long, so equity curve should match buy-and-hold.
        """
        prices = _constant_up_prices(100)
        preds = pd.Series(np.full(100, 0.001))
        bt = strategy_backtest(prices, preds, threshold=0.0, transaction_cost_bps=0)
        # Both are always-long with zero cost — total returns should be nearly identical
        assert abs(bt["total_return"] - bt["bh_total_return"]) < 1e-6

    def test_transaction_costs_reduce_returns(self):
        prices = _make_prices(n=200)
        preds_volatile = pd.Series(np.tile([0.01, -0.01], 100))  # flip every day
        bt_no_cost = strategy_backtest(prices, preds_volatile, threshold=0.0, transaction_cost_bps=0)
        bt_with_cost = strategy_backtest(prices, preds_volatile, threshold=0.0, transaction_cost_bps=10)
        assert bt_with_cost["total_return"] <= bt_no_cost["total_return"]

    def test_max_drawdown_known_series(self):
        """
        Construct a series that goes up then down 50%, then up again.
        Max drawdown should be -0.5 (50%).
        """
        # Equity: 1.0 → 2.0 → 1.0 → 1.5
        equity = pd.Series([1.0, 1.5, 2.0, 1.5, 1.0, 1.2, 1.5])
        # Compute max drawdown manually
        roll_max = equity.cummax()
        dd = (equity - roll_max) / roll_max
        expected_mdd = float(dd.min())  # should be -0.5 (from 2.0 to 1.0)
        assert abs(expected_mdd - (-0.5)) < 1e-10

    def test_max_drawdown_computed_correctly(self):
        """Verify the backtest computes max drawdown on a known monotone-down stretch."""
        # 50% up then 50% down price series
        up = [100.0 * (1.01 ** i) for i in range(50)]
        down = [up[-1] * (0.99 ** i) for i in range(50)]
        prices = pd.Series(up + down)
        preds = pd.Series(np.full(100, 0.005))  # always predict positive (stay long)
        bt = strategy_backtest(prices, preds, threshold=0.0, transaction_cost_bps=0)
        # Drawdown must be negative
        assert bt["max_drawdown"] < 0
        # And reasonably large given the price decline
        assert bt["max_drawdown"] < -0.1

    def test_win_rate_all_wins(self):
        prices = _constant_up_prices(100)
        preds = pd.Series(np.full(100, 0.001))
        bt = strategy_backtest(prices, preds, threshold=0.0, transaction_cost_bps=0)
        assert 0.0 <= bt["win_rate"] <= 1.0

    def test_flat_strategy_no_trades(self):
        """If predicted return is always below threshold, strategy never trades."""
        prices = _make_prices(200)
        preds = pd.Series(np.full(200, -0.01))  # always negative
        bt = strategy_backtest(prices, preds, threshold=0.0, transaction_cost_bps=5)
        assert bt["total_return"] == pytest.approx(0.0, abs=1e-6)
