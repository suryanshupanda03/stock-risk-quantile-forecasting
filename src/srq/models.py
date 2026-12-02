"""Quantile models.

* QuantileXGB: one XGBoost model per quantile (pinball loss), trained on
  volatility-scaled returns, followed by monotone re-sorting so quantiles
  never cross, and split-conformal calibration per quantile.
* Baselines: historical simulation (rolling empirical quantiles) and a
  GARCH(1,1) model with Student-t innovations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from arch import arch_model
from scipy import stats

QUANTILES = np.array([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])


def non_crossing(q: np.ndarray) -> np.ndarray:
    """Sort each row so predicted quantiles are monotone in tau."""
    return np.sort(q, axis=1)


class QuantileXGB:
    """Per-quantile XGBoost on returns scaled by a volatility proxy.

    Scaling by an ex-ante volatility estimate (blend of VIX-implied and
    21-day realized vol) makes the target roughly stationary, which lets the
    trees learn the *shape* of the distribution while the scale tracks the
    current risk regime.
    """

    def __init__(self, quantiles=QUANTILES, n_estimators=300, max_depth=3,
                 learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=20, seed=0):
        self.quantiles = np.asarray(quantiles)
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=learning_rate, subsample=subsample,
                           colsample_bytree=colsample_bytree,
                           min_child_weight=min_child_weight,
                           random_state=seed, tree_method="hist")
        self.models: list[xgb.XGBRegressor] = []
        self.offsets = np.zeros(len(self.quantiles))

    @staticmethod
    def scale(X: pd.DataFrame) -> np.ndarray:
        return (0.5 * X["vix_daily"] + 0.5 * X["rv_21"]).to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series):
        s = self.scale(X)
        z = y.to_numpy() / s
        self.models = []
        for tau in self.quantiles:
            m = xgb.XGBRegressor(objective="reg:quantileerror",
                                 quantile_alpha=float(tau), **self.params)
            m.fit(X, z)
            self.models.append(m)
        return self

    def predict_scaled(self, X: pd.DataFrame, sort: bool = True) -> np.ndarray:
        z = np.column_stack([m.predict(X) for m in self.models]) + self.offsets
        return non_crossing(z) if sort else z

    def predict(self, X: pd.DataFrame, sort: bool = True) -> np.ndarray:
        return self.predict_scaled(X, sort=sort) * self.scale(X)[:, None]

    def calibrate(self, X: pd.DataFrame, y: pd.Series):
        """Split-conformal shift per quantile on a held-out calibration set.

        For quantile tau we add the empirical tau-quantile of the scaled
        residual (z - q_tau), so that on the calibration set exactly a tau
        fraction of outcomes fall below the shifted quantile.
        """
        self.offsets = np.zeros(len(self.quantiles))
        z = y.to_numpy() / self.scale(X)
        q = self.predict_scaled(X)
        resid = z[:, None] - q
        self.offsets = np.array([np.quantile(resid[:, j], tau)
                                 for j, tau in enumerate(self.quantiles)])
        return self


def historical_simulation(returns: pd.Series, index, window=250,
                          quantiles=QUANTILES) -> np.ndarray:
    """Empirical quantiles of the last `window` returns known at day t."""
    out = np.full((len(index), len(quantiles)), np.nan)
    r = returns
    pos = r.index.get_indexer(index)
    vals = r.to_numpy()
    for i, p in enumerate(pos):
        hist = vals[max(0, p - window + 1): p + 1]
        hist = hist[~np.isnan(hist)]
        out[i] = np.quantile(hist, quantiles)
    return out


def garch_t_forecasts(returns: pd.Series, test_index, refit_every=21,
                      window=1500, quantiles=QUANTILES) -> np.ndarray:
    """One-step-ahead GARCH(1,1)-t quantiles, refit on a rolling window.

    `test_index` must be consecutive trading days. Returns are scaled by 100
    for numerical stability. Between refits the parameters stay fixed and the
    variance recursion is rolled forward one observed day at a time, so each
    forecast uses only data up to and including day t.
    """
    r = returns.dropna() * 100.0
    pos = r.index.get_indexer(test_index)
    if (pos < 0).any() or (np.diff(pos) != 1).any():
        raise ValueError("test_index must be consecutive days present in returns")
    out = np.full((len(test_index), len(quantiles)), np.nan)
    prm = None
    sigma2_cur = None  # conditional variance of day p
    for i, p in enumerate(pos):
        if i % refit_every == 0:
            train = r.iloc[max(0, p - window + 1): p + 1]
            res = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1,
                             dist="t", rescale=False).fit(disp="off")
            prm = res.params
            sigma2_cur = float(res.conditional_volatility.iloc[-1]) ** 2
        eps = r.iloc[p] - prm["mu"]
        s2_next = prm["omega"] + prm["alpha[1]"] * eps**2 + prm["beta[1]"] * sigma2_cur
        nu = prm["nu"]
        tq = stats.t.ppf(quantiles, nu) * np.sqrt((nu - 2) / nu)
        out[i] = (prm["mu"] + np.sqrt(s2_next) * tq) / 100.0
        sigma2_cur = s2_next
    return out
