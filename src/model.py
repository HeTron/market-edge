"""LightGBM training, prediction, and multi-step forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import FEATURE_COLS

DEFAULT_PARAMS: dict = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": 42,
    "verbose": -1,
}

# Lag column names in order — used for multi-step shifting
_LAG_COLS = ["lag_1", "lag_5", "lag_10", "lag_30"]
_LAG_STEPS = [1, 5, 10, 30]


@st.cache_resource
def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict | None = None,
) -> LGBMRegressor:
    """Fit LGBMRegressor on full (X, y). Cached by Streamlit per unique call."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    model = LGBMRegressor(**p)
    model.fit(X, y)
    return model


def predict_returns(model: LGBMRegressor, X: pd.DataFrame) -> np.ndarray:
    """Single-pass prediction of log returns."""
    return model.predict(X)


def multi_step_forecast(
    model: LGBMRegressor,
    last_row: pd.Series,
    n_days: int = 10,
) -> np.ndarray:
    """
    Iteratively forecast next n_days log returns.
    Properly shifts lag window each step — fixes the original bug where every
    lag ended up identical (features[7]=pred, [8]=[7], [9]=[8]...).
    """
    predicted_returns: list[float] = []

    # Work with a plain numpy array; maintain a rolling buffer of recent log-returns
    # so we can rebuild lag features correctly.
    # The buffer stores the last 30 actual + predicted log returns (oldest first).
    lag_buffer: list[float] = []
    for lag in _LAG_STEPS:
        val = last_row.get(f"lag_{lag}", 0.0)
        lag_buffer.append(float(val) if not np.isnan(float(val)) else 0.0)
    # lag_buffer[0]=lag_1, [1]=lag_5, [2]=lag_10, [3]=lag_30

    # Build a dict from last_row for non-lag features (these stay approximately constant)
    state = last_row.to_dict()

    for step in range(n_days):
        row_dict = {col: state.get(col, 0.0) for col in FEATURE_COLS}

        # Assign lag features from rolling history
        # At each step: lag_1 = return predicted 1 step ago, lag_5 = 5 steps ago, etc.
        # We maintain a deque-style history of predicted returns.
        history = predicted_returns  # returns so far this loop

        def _get_lag(n: int) -> float:
            """Return log return from n steps before the current prediction."""
            if n <= len(history):
                return history[-n]
            # fall back to the original lag values from last_row
            idx = _LAG_STEPS.index(n) if n in _LAG_STEPS else -1
            if idx >= 0:
                return lag_buffer[idx]
            return 0.0

        row_dict["lag_1"] = _get_lag(1)
        row_dict["lag_5"] = _get_lag(5)
        row_dict["lag_10"] = _get_lag(10)
        row_dict["lag_30"] = _get_lag(30)

        row_df = pd.DataFrame([row_dict])[FEATURE_COLS]
        pred = float(model.predict(row_df)[0])
        predicted_returns.append(pred)

        # Update current log_return in state so it feeds the next step's lag_1
        state["log_return"] = pred
        state["pct_return"] = float(np.expm1(pred))

    return np.array(predicted_returns)


def forecast_to_prices(last_price: float, predicted_returns: np.ndarray) -> np.ndarray:
    """Convert predicted log returns to future prices via exp-cumsum."""
    cumulative = np.cumsum(predicted_returns)
    return last_price * np.exp(cumulative)


def walk_forward_metrics(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    params: dict | None = None,
) -> dict:
    """
    Walk-forward cross-validation using TimeSeriesSplit.
    Returns per-fold and mean MAE, RMSE, R2.
    """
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
    }
