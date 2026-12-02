"""Forecast evaluation and Value-at-Risk backtests."""
from __future__ import annotations

import numpy as np
from scipy import stats


def pinball_loss(y: np.ndarray, q: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Mean pinball (quantile) loss per quantile level."""
    diff = y[:, None] - q
    return np.mean(np.maximum(quantiles * diff, (quantiles - 1) * diff), axis=0)


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def crossing_rate(q: np.ndarray) -> float:
    """Share of rows where some higher quantile is below a lower one."""
    return float(np.mean((np.diff(q, axis=1) < 0).any(axis=1)))


def kupiec_pof(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test.

    hits: 1 when the loss exceeded VaR. Returns (LR statistic, p-value).
    """
    hits = np.asarray(hits, dtype=int)
    n, x = len(hits), int(hits.sum())
    phat = x / n
    def ll(prob):
        prob = min(max(prob, 1e-12), 1 - 1e-12)
        return (n - x) * np.log(1 - prob) + x * np.log(prob)
    lr = -2.0 * (ll(p) - ll(phat))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) test that VaR breaches are not clustered."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    def xlogy(k, p):
        return 0.0 if k == 0 else k * np.log(max(p, 1e-12))
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = (xlogy(n00, 1 - pi0) + xlogy(n01, pi0)
           + xlogy(n10, 1 - pi1) + xlogy(n11, pi1))
    lr = -2.0 * (ll0 - ll1)
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def var_backtest(y: np.ndarray, var_q: np.ndarray, p: float) -> dict:
    """Backtest a VaR forecast given as the p-quantile of returns."""
    hits = (y < var_q).astype(int)
    lr_uc, p_uc = kupiec_pof(hits, p)
    lr_ind, p_ind = christoffersen_independence(hits)
    lr_cc = lr_uc + lr_ind
    return {
        "level": p,
        "n": int(len(y)),
        "breaches": int(hits.sum()),
        "expected": round(p * len(y), 1),
        "breach_rate": float(hits.mean()),
        "kupiec_p": p_uc,
        "christoffersen_p": p_ind,
        "cc_p": float(1 - stats.chi2.cdf(lr_cc, 2)),
    }


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """Diebold-Mariano test on per-day losses (a - b), Newey-West variance.

    A negative statistic means model a has lower loss. Returns (stat, two-sided p).
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dc = d - d.mean()
    var = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * np.dot(dc[k:], dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def daily_pinball(y: np.ndarray, q: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Pinball loss averaged over quantile levels, one value per day."""
    diff = y[:, None] - q
    return np.mean(np.maximum(quantiles * diff, (quantiles - 1) * diff), axis=1)
