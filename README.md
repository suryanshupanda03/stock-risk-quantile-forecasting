# Stock Risk Quantile Forecasting

Probabilistic next-day return forecasts and Value-at-Risk (VaR) for the S&P 500 ETF (SPY), using gradient-boosted quantile regression, backtested walk-forward over 15 years against GARCH(1,1)-t and historical simulation.

This takes the quantile-regression approach from my [PJM load forecasting project](https://github.com/suryanshupanda03/ProbabilisticForecastingSystem) and applies it to market risk. Instead of one point forecast, the model predicts nine quantiles of tomorrow's return (1%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 99%). The 1% and 5% quantiles are the 1-day 99% and 95% VaR.

![Forecast bands](results/fan_chart.png)

## Results

Test period: **3 Jan 2012 – 30 Nov 2026, 3,749 trading days**, all out of sample. Data: SPY and VIX daily, 2005-01-03 to 2026-12-01 (Yahoo Finance).

| Model | Mean pinball loss (×1e-4) | vs GARCH | 90% interval coverage | Avg 90% interval width |
|---|---|---|---|---|
| **XGBoost quantile** | **16.26** | **−2.9%** | 90.8% | **2.91%** |
| XGBoost quantile + conformal | 16.45 | −1.7% | 88.9% | 2.78% |
| GARCH(1,1)-t | 16.74 | — | 89.9% | 2.98% |
| Historical simulation (250d) | 18.02 | +7.7% | 89.7% | 3.15% |

* XGBoost has lower pinball loss than GARCH(1,1)-t in **all 15 test years**. Diebold–Mariano test against GARCH: statistic −10.1, p < 0.001.
* Against historical simulation it is 9.8% lower overall (DM statistic −6.3, p < 0.001). 2017, a very calm year, is close to a tie (7.89 vs 7.89).
* The gains are largest in the tails: pinball loss at the 99% quantile is 15% lower than GARCH and at the 1% quantile 6% lower.
* Before re-sorting, raw per-quantile predictions crossed on 1 of 3,749 days (0.03%). After re-sorting, no forecast has crossing quantiles.

### VaR backtests

Kupiec test: is the breach rate right? Christoffersen test: are breaches independent of each other? p > 0.05 means the test does not reject.

| Model | 99% VaR breaches (expected 37.5) | Kupiec p | 95% VaR breaches (expected 187.5) | Kupiec p |
|---|---|---|---|---|
| **XGBoost quantile** | **40** | **0.68** | 157 | 0.02 |
| XGBoost + conformal | 46 | 0.18 | 213 | 0.06 |
| GARCH(1,1)-t | 61 | < 0.001 | 254 | < 0.001 |
| Historical simulation | 57 | 0.003 | 188 | 0.97 |

At 99%, only the two XGBoost variants pass the Kupiec test. GARCH-t breaches 63% more often than it should.

![Pinball loss by year](results/pinball_by_year.png)

### Limitations

These results are reported as they came out, not tuned to look good:

* **Breaches still cluster.** All models fail the Christoffersen independence test at 99% (XGBoost p = 0.001). In crashes such as March 2020, several breaches come in a row before the bands catch up.
* **The base model is conservative at 95%.** It has 157 breaches against 187.5 expected (Kupiec p = 0.02), so the 5% quantile sits a little too low.
* **Conformal calibration is a trade-off, not a free win.** Shifting quantiles using the previous year fixes the 95% breach rate (p = 0.06) but raises pinball loss by 1.2%. Volatility regimes change from one year to the next, so last year's calibration error is only a rough guide to this year's.
* This is a single-asset study. It forecasts the distribution of returns and is not a trading strategy.

## Method

**Features** (all known at the close of day t): lagged returns, realized volatility over 5/10/21/63 days, Parkinson high–low range volatility, 21/63-day momentum, 63-day drawdown, VIX level, VIX changes and VIX relative to its 21-day average, and day of week. The target is the log return from close t to close t+1. A unit test checks that changing future prices leaves past features unchanged, so there is no lookahead.

**Model.** One XGBoost model per quantile with pinball (quantile) loss. Returns are divided by a volatility estimate (the average of VIX-implied daily vol and 21-day realized vol) before training. The trees then learn the *shape* of the distribution while the scale follows the current risk regime. Predictions are re-sorted so quantiles never cross.

**Conformal variant.** Each quantile is shifted by the matching quantile of its residuals on the previous year (split conformal).

**Walk-forward protocol.** For each test year Y, the model is trained on all data before Y−1, calibrated on Y−1, and forecasts every day of Y. It is retrained every year.

**Baselines.**
* GARCH(1,1) with Student-t errors, refit every 21 days on a rolling 1,500-day window, with the variance updated daily.
* Historical simulation: empirical quantiles of the last 250 returns.

**Evaluation.** Pinball loss per quantile, interval coverage and width, Kupiec and Christoffersen VaR tests, and a Diebold–Mariano test on daily pinball loss with a Newey–West variance.

## Run it

```bash
pip install -r requirements.txt
python fetch_data.py                 # downloads SPY + ^VIX into data/
python run_pipeline.py               # walk-forward backtest -> results/
python make_figures.py               # charts
pytest                               # 10 tests
```

The full backtest takes about 30 seconds on a laptop CPU. Raw price data is not committed. Yahoo revises adjusted prices after dividends, so a fresh download can change the last decimal places of the results.

## Layout

```
src/srq/data.py         loading and validation
src/srq/features.py     feature engineering (no lookahead)
src/srq/models.py       XGBoost quantile model, GARCH-t and historical-simulation baselines
src/srq/evaluation.py   pinball loss, coverage, Kupiec, Christoffersen, Diebold–Mariano
run_pipeline.py         walk-forward backtest
results/                metrics.json, per-year losses, forecasts, charts
tests/                  unit tests
```

## License

MIT
