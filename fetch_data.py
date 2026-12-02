"""Download SPY and VIX daily history from Yahoo Finance into data/spy_vix_daily.csv.

    pip install yfinance
    python fetch_data.py --start 2005-01-01

Yahoo revises adjusted closes when dividends are paid, so a fresh download can
differ slightly from the snapshot used for the results in README.md.
"""
import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default="data/spy_vix_daily.csv")
    a = ap.parse_args()

    spy = yf.download("SPY", start=a.start, end=a.end, auto_adjust=False, progress=False)
    vix = yf.download("^VIX", start=a.start, end=a.end, auto_adjust=False, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
        vix.columns = vix.columns.get_level_values(0)

    df = pd.DataFrame({
        "adj_close": spy["Adj Close"],
        "high": spy["High"],
        "low": spy["Low"],
        "vix_close": vix["Close"],
    }).dropna()
    df.index.name = "date"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, float_format="%.6f")
    print(f"saved {len(df)} rows {df.index[0].date()}..{df.index[-1].date()} -> {a.out}")


if __name__ == "__main__":
    main()
