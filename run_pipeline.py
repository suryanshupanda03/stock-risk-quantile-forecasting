"""Walk-forward evaluation of next-day SPY return quantile forecasts.

For every test year Y the model is trained on all data before year Y-1,
conformally calibrated on year Y-1, then used to forecast each day of year Y.
Nothing from year Y is seen before it is forecast.

Usage:
    python run_pipeline.py --data data/spy_vix_daily.csv --test-start 2012
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd

from srq.data import load_prices, log_returns
from srq.evaluation import (coverage, crossing_rate, daily_pinball,
                            diebold_mariano, pinball_loss, var_backtest)
from srq.features import build_features, split_xy
from srq.models import (QUANTILES, QuantileXGB, garch_t_forecasts,
                        historical_simulation)


def walk_forward(feats: pd.DataFrame, test_start: int, seed: int = 0):
    data = feats.dropna()
    X, y = split_xy(data)
    years = sorted(set(data.index.year))
    cal_preds, raw_preds, unsorted = [], [], []
    for Y in [yr for yr in years if yr >= test_start]:
        tr = data.index.year < Y - 1
        cal = data.index.year == Y - 1
        te = data.index.year == Y
        m = QuantileXGB(seed=seed).fit(X[tr], y[tr])
        unsorted.append(m.predict(X[te], sort=False))
        raw_preds.append(pd.DataFrame(m.predict(X[te]), index=X[te].index, columns=QUANTILES))
        m.calibrate(X[cal], y[cal])
        cal_preds.append(pd.DataFrame(m.predict(X[te]), index=X[te].index, columns=QUANTILES))
        print(f"  year {Y}: train={tr.sum()} cal={cal.sum()} test={te.sum()}")
    return (pd.concat(cal_preds), pd.concat(raw_preds),
            np.vstack(unsorted), y)


def summarize(name, yv, q, quantiles):
    pl = pinball_loss(yv, q, quantiles)
    idx = {t: i for i, t in enumerate(quantiles)}
    return {
        "model": name,
        "mean_pinball_x1e4": float(pl.mean() * 1e4),
        "pinball_by_q_x1e4": {f"{t:.2f}": float(v * 1e4) for t, v in zip(quantiles, pl)},
        "cov_98": coverage(yv, q[:, idx[0.01]], q[:, idx[0.99]]),
        "cov_90": coverage(yv, q[:, idx[0.05]], q[:, idx[0.95]]),
        "cov_80": coverage(yv, q[:, idx[0.10]], q[:, idx[0.90]]),
        "cov_50": coverage(yv, q[:, idx[0.25]], q[:, idx[0.75]]),
        "mean_width_90_pct": float(np.mean(q[:, idx[0.95]] - q[:, idx[0.05]]) * 100),
        "crossing_rate": crossing_rate(q),
        "var_1pct": var_backtest(yv, q[:, idx[0.01]], 0.01),
        "var_5pct": var_backtest(yv, q[:, idx[0.05]], 0.05),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/spy_vix_daily.csv")
    ap.add_argument("--test-start", type=int, default=2012)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)

    t0 = time.time()
    df = load_prices(args.data)
    feats = build_features(df)
    print(f"data: {df.index[0].date()} .. {df.index[-1].date()} ({len(df)} days)")

    print("XGBoost quantile model (walk-forward):")
    q_cal, q_raw, q_unsorted, y = walk_forward(feats, args.test_start)
    test_idx = q_cal.index
    yv = y.loc[test_idx].to_numpy()

    r = log_returns(df["adj_close"])
    print("historical simulation baseline ...")
    q_hs = historical_simulation(r, test_idx)
    print("GARCH(1,1)-t baseline ...")
    q_garch = garch_t_forecasts(r, test_idx)

    models = {
        "xgb_quantile": q_raw.to_numpy(),
        "xgb_quantile_conformal": q_cal.to_numpy(),
        "garch11_t": q_garch,
        "historical_sim_250d": q_hs,
    }
    rows = [summarize(k, yv, v, QUANTILES) for k, v in models.items()]
    by = {row["model"]: row for row in rows}
    for row in rows:
        row["pinball_vs_hs_pct"] = float((1 - row["mean_pinball_x1e4"] / by["historical_sim_250d"]["mean_pinball_x1e4"]) * 100)
        row["pinball_vs_garch_pct"] = float((1 - row["mean_pinball_x1e4"] / by["garch11_t"]["mean_pinball_x1e4"]) * 100)

    daily = {k: daily_pinball(yv, v, QUANTILES) for k, v in models.items()}
    dm = {}
    for a in ("xgb_quantile", "xgb_quantile_conformal"):
        for b in ("garch11_t", "historical_sim_250d"):
            s, p = diebold_mariano(daily[a], daily[b])
            dm[f"{a}_vs_{b}"] = {"stat": s, "p_value": p}

    years = pd.Series(test_idx.year, index=test_idx)
    yearly = pd.DataFrame({k: pd.Series(v, index=test_idx).groupby(years.values).mean() * 1e4
                           for k, v in daily.items()})
    yearly.index.name = "year"
    yearly.to_csv(out / "pinball_by_year_x1e4.csv", float_format="%.3f")

    meta = {
        "data_start": str(df.index[0].date()), "data_end": str(df.index[-1].date()),
        "test_start": str(test_idx[0].date()), "test_end": str(test_idx[-1].date()),
        "n_test_days": int(len(test_idx)),
        "crossing_rate_before_sort": crossing_rate(q_unsorted),
        "years_xgb_beats_garch": int((yearly["xgb_quantile"] < yearly["garch11_t"]).sum()),
        "years_xgb_beats_hs": int((yearly["xgb_quantile"] < yearly["historical_sim_250d"]).sum()),
        "n_years": int(len(yearly)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    json.dump({"meta": meta, "models": rows, "diebold_mariano": dm},
              open(out / "metrics.json", "w"), indent=2)

    for name, q in (("xgb_quantile", q_raw), ("xgb_quantile_conformal", q_cal)):
        fc = pd.DataFrame(q.to_numpy(), index=test_idx,
                          columns=[f"q{int(round(t*100)):02d}" for t in QUANTILES])
        fc["realized"] = yv
        fc.to_csv(out / f"forecasts_{name}.csv", float_format="%.6f")

    print(json.dumps(meta, indent=2))
    for row in rows:
        v5, v1 = row["var_5pct"], row["var_1pct"]
        print(f"{row['model']:24s} pinball={row['mean_pinball_x1e4']:.3f} "
              f"vsGARCH={row['pinball_vs_garch_pct']:+.1f}% vsHS={row['pinball_vs_hs_pct']:+.1f}% "
              f"cov90={row['cov_90']:.3f} cov50={row['cov_50']:.3f} "
              f"VaR5 {v5['breaches']}/{v5['expected']} (uc p={v5['kupiec_p']:.3f}, ind p={v5['christoffersen_p']:.3f}) "
              f"VaR1 {v1['breaches']}/{v1['expected']} (uc p={v1['kupiec_p']:.3f}, ind p={v1['christoffersen_p']:.3f})")
    print(json.dumps(dm, indent=2))
    print(yearly.round(2).to_string())


if __name__ == "__main__":
    main()
