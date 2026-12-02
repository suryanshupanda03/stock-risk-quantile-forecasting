import numpy as np
import pandas as pd
import pytest

from srq.evaluation import (christoffersen_independence, coverage,
                            crossing_rate, kupiec_pof, pinball_loss)
from srq.features import build_features
from srq.models import QUANTILES, QuantileXGB, historical_simulation, non_crossing


def synthetic_prices(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    # GARCH-like volatility so the model has something to learn
    vol = np.empty(n); vol[0] = 0.01; r = np.empty(n)
    for t in range(n):
        if t:
            vol[t] = np.sqrt(1e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * vol[t - 1] ** 2)
        r[t] = vol[t] * rng.standard_t(6) / np.sqrt(1.5)
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2010-01-01", periods=n)
    hl = np.abs(rng.normal(0, 1, n)) * vol + 1e-4
    return pd.DataFrame({"adj_close": close, "high": close * np.exp(hl),
                         "low": close, "vix_close": vol * np.sqrt(252) * 100 * 1.1},
                        index=idx)


def test_features_have_no_lookahead():
    df = synthetic_prices()
    f1 = build_features(df)
    # Change the future: features up to day t must not move
    t = 1000
    df2 = df.copy()
    df2.iloc[t + 1:, :] *= 1.5
    f2 = build_features(df2)
    feats = [c for c in f1.columns if c != "target"]
    pd.testing.assert_frame_equal(f1[feats].iloc[: t + 1], f2[feats].iloc[: t + 1])


def test_target_is_next_day_return():
    df = synthetic_prices()
    f = build_features(df)
    r = np.log(df["adj_close"]).diff()
    assert np.allclose(f["target"].iloc[:-1].to_numpy(), r.iloc[1:].to_numpy(), equal_nan=True)


def test_non_crossing_sorts_rows():
    q = np.array([[0.3, 0.1, 0.2], [0.1, 0.2, 0.3]])
    assert crossing_rate(q) == 0.5
    assert crossing_rate(non_crossing(q)) == 0.0


def test_model_outputs_monotone_quantiles():
    f = build_features(synthetic_prices()).dropna()
    X, y = f.drop(columns="target"), f["target"]
    m = QuantileXGB(n_estimators=50).fit(X.iloc[:800], y.iloc[:800])
    m.calibrate(X.iloc[800:1000], y.iloc[800:1000])
    q = m.predict(X.iloc[1000:])
    assert q.shape == (len(X) - 1000, len(QUANTILES))
    assert crossing_rate(q) == 0.0


def test_conformal_calibration_is_exact_on_calibration_set():
    f = build_features(synthetic_prices()).dropna()
    X, y = f.drop(columns="target"), f["target"]
    m = QuantileXGB(n_estimators=50).fit(X.iloc[:800], y.iloc[:800])
    Xc, yc = X.iloc[800:1300], y.iloc[800:1300]
    m.calibrate(Xc, yc)
    q = m.predict(Xc)
    below = (yc.to_numpy()[:, None] <= q).mean(axis=0)
    assert np.allclose(below, QUANTILES, atol=0.02)


def test_pinball_loss_known_value():
    y = np.array([1.0]); q = np.array([[0.0]])
    assert pinball_loss(y, q, np.array([0.9]))[0] == pytest.approx(0.9)
    assert pinball_loss(y, q, np.array([0.1]))[0] == pytest.approx(0.1)


def test_coverage():
    y = np.array([0, 1, 2, 3])
    assert coverage(y, np.full(4, 1), np.full(4, 2)) == 0.5


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    rng = np.random.default_rng(1)
    hits = (rng.random(5000) < 0.05).astype(int)
    assert kupiec_pof(hits, 0.05)[1] > 0.05
    assert kupiec_pof(hits, 0.01)[1] < 1e-6


def test_christoffersen_detects_clustering():
    clustered = np.array(([0] * 90 + [1] * 10) * 20)
    assert christoffersen_independence(clustered)[1] < 1e-6


def test_historical_simulation_uses_only_past():
    r = pd.Series(np.arange(300, dtype=float), index=pd.bdate_range("2020-01-01", periods=300))
    q = historical_simulation(r, r.index[[260]], window=250, quantiles=np.array([0.0, 1.0]))
    assert q[0, 0] == 11.0 and q[0, 1] == 260.0
