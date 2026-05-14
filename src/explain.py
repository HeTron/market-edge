"""Claude-powered plain-English prediction explainer."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = (
    "You are a quantitative analyst. Given a stock forecast and the underlying features "
    "(RSI, momentum, cross-asset signals), explain the prediction in 3-4 plain-English sentences. "
    "Be specific about which signals support the forecast and which work against it. "
    "Do not give financial advice; this is for educational/exploratory use. Caveats once at the end."
)


@st.cache_data(ttl=300)
def explain_prediction(
    ticker: str,
    current_price: float,
    predicted_prices: list[float],
    features_snapshot: dict[str, Any],
    model_metrics: dict[str, Any],
) -> str:
    """Call Claude to explain the forecast. Cached 5 min to avoid redundant API calls."""
    api_key = os.getenv("ANTHROPIC_API_KEY") or st.secrets.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return "_Claude explanation unavailable — set ANTHROPIC_API_KEY in .env or Streamlit secrets._"

    client = Anthropic(api_key=api_key)

    horizon = len(predicted_prices)
    final_price = predicted_prices[-1] if predicted_prices else current_price
    pct_change = ((final_price - current_price) / current_price) * 100

    feature_lines = "\n".join(
        f"  - {k}: {v:.4f}" if isinstance(v, float) else f"  - {k}: {v}"
        for k, v in features_snapshot.items()
    )

    user_msg = (
        f"Ticker: {ticker}\n"
        f"Current price: ${current_price:.2f}\n"
        f"Forecast horizon: {horizon} trading days\n"
        f"Predicted price in {horizon} days: ${final_price:.2f} ({pct_change:+.2f}%)\n"
        f"Predicted price path: {[round(p, 2) for p in predicted_prices]}\n\n"
        f"Key features at forecast time:\n{feature_lines}\n\n"
        f"Model cross-validation metrics (on held-out data):\n"
        f"  - Mean MAE (log returns): {model_metrics.get('mean_mae', 'N/A')}\n"
        f"  - Mean RMSE: {model_metrics.get('mean_rmse', 'N/A')}\n"
        f"  - Mean R²: {model_metrics.get('mean_r2', 'N/A')}\n\n"
        "Please explain this forecast in 3-4 sentences."
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=400,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    return response.content[0].text
