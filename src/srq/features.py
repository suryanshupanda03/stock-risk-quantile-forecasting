"""Feature engineering.

Every feature in row t uses information available at the close of day t.
The target in row t is the log return from close t to close t+1, so the
model forecasts tomorrow's return distribution from today's information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import log_returns


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    r = log_returns(df["adj_close"])
    hl = np.log(df["high"] / df["low"])
    # Parkinson range-based variance estimator, per day
    park = hl**2 / (4.0 * np.log(2.0))
    vix = df["vix_close"]

    f = pd.DataFrame(index=df.index)
    for lag in range(1, 6):
        f[f"ret_lag{lag}"] = r.shift(lag - 1)  # lag1 = today's return
    for w in (5, 10, 21, 63):
        f[f"rv_{w}"] = np.sqrt((r**2).rolling(w).mean())
    for w in (5, 21):
        f[f"park_{w}"] = np.sqrt(park.rolling(w).mean())
    f["abs_ret"] = r.abs()
    f["neg_ret"] = np.minimum(r, 0.0)
    f["mom_21"] = r.rolling(21).sum()
    f["mom_63"] = r.rolling(63).sum()
    f["vix"] = vix / 100.0
    f["vix_daily"] = vix / 100.0 / np.sqrt(252.0)  # VIX as implied daily vol
    f["vix_chg_1"] = np.log(vix).diff()
    f["vix_chg_5"] = np.log(vix).diff(5)
    f["vix_ma_ratio"] = vix / vix.rolling(21).mean()
    f["drawdown_63"] = np.log(df["adj_close"] / df["adj_close"].rolling(63).max())
    f["dow"] = df.index.dayofweek

    f["target"] = r.shift(-1)  # next-day log return
    return f


def split_xy(f: pd.DataFrame):
    feats = [c for c in f.columns if c != "target"]
    return f[feats], f["target"]
