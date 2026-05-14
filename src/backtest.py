"""Walk-forward backtesting and strategy performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from lightgbm import LGBMRegressor

from src.model import DEFAULT_PARAMS


def _max_drawdown(equity: pd.Series) -> float:
    """Maximum drawdown as a negative fraction (e.g. -0.25 = -25%)."""
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    return float(drawdown.min())


def _sharpe(returns: pd.Series, periods: int = 252) -> float:
    """Annualized Sharpe ratio (assumes zero risk-free rate)."""
    if returns.std() == 0:
        return 0.0
    return float((returns.mean() / returns.std()) * np.sqrt(periods))


def walk_forward_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    params: dict | None = None,
) -> dict:
    """
    Walk-forward CV with TimeSeriesSplit.
    Returns fold-level and mean MAE, RMSE, R2.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    tscv = TimeSeriesSplit(n_splits=n_splits)
    p = {**DEFAULT_PARAMS, **(params or {})}
    maes, rmses, r2s = [], [], []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        m = LGBMRegressor(**p)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)

        maes.append(float(mean_absolute_error(y_te, preds)))
        rmses.append(float(np.sqrt(mean_squared_error(y_te, preds))))
        r2s.append(float(r2_score(y_te, preds)))

    return {
        "mae": maes,
        "rmse": rmses,
        "r2": r2s,
        "mean_mae": float(np.mean(maes)),
        "mean_rmse": float(np.mean(rmses)),
        "mean_r2": float(np.mean(r2s)),
        "n_splits": n_splits,
    }


def strategy_backtest(
    prices: pd.Series,
    predicted_returns: pd.Series,
    threshold: float = 0.0,
    transaction_cost_bps: float = 5,
) -> dict:
    """
    Long-only strategy: go long when predicted_return > threshold, else flat.
    Transaction costs applied in bps on every position change.

    Returns equity curve and performance metrics vs buy-and-hold.
    Both series must be aligned on the same index.
    """
    tc = transaction_cost_bps / 10_000

    # Align
    combined = pd.DataFrame({"price": prices, "pred_return": predicted_returns}).dropna()
    actual_returns = combined["price"].pct_change().shift(-1)  # return realized day t→t+1

    position = (combined["pred_return"] > threshold).astype(float)
    position_change = position.diff().abs().fillna(0)
    cost = position_change * tc

    strat_returns = (position * actual_returns) - cost
    strat_returns = strat_returns.dropna()

    # Equity curves (start at 1.0)
    strat_equity = (1 + strat_returns).cumprod()
    bh_returns = actual_returns.loc[strat_returns.index]
    bh_equity = (1 + bh_returns).cumprod()

    def _annualized(total: float, n: int) -> float:
        if n < 2:
            return 0.0
        years = n / 252
        return float((1 + total) ** (1 / years) - 1)

    n = len(strat_returns)
    strat_total = float(strat_equity.iloc[-1] - 1)
    bh_total = float(bh_equity.iloc[-1] - 1)

    num_trades = int(position_change.sum())
    long_days = int(position.sum())
    wins = int((strat_returns > 0).sum())
    total_signals = int((strat_returns != 0).sum())
    win_rate = float(wins / total_signals) if total_signals > 0 else 0.0

    return {
        "strategy_equity": strat_equity,
        "buyhold_equity": bh_equity,
        "strategy_returns": strat_returns,
        # Strategy metrics
        "total_return": strat_total,
        "annualized_return": _annualized(strat_total, n),
        "sharpe": _sharpe(strat_returns),
        "max_drawdown": _max_drawdown(strat_equity),
        "win_rate": win_rate,
        "num_trades": num_trades,
        "long_days": long_days,
        # Buy-and-hold baseline
        "bh_total_return": bh_total,
        "bh_annualized_return": _annualized(bh_total, n),
        "bh_sharpe": _sharpe(bh_returns),
        "bh_max_drawdown": _max_drawdown(bh_equity),
    }
