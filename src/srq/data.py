"""Data loading.

The pipeline works on a daily CSV with these columns:

    date, adj_close, high, low, vix_close

`fetch_data.py` builds that file from Yahoo Finance (SPY + ^VIX) with
yfinance. Raw price data is not committed to the repository.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["date", "adj_close", "high", "low", "vix_close"]


def load_prices(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[REQUIRED].dropna().sort_values("date").drop_duplicates("date")
    if (df["adj_close"] <= 0).any() or (df["high"] < df["low"]).any():
        raise ValueError("invalid prices (non-positive close or high < low)")
    return df.set_index("date")


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff()
