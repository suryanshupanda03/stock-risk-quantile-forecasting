"""Plots from the saved walk-forward results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path("results")
fc = pd.read_csv(R / "forecasts_xgb_quantile.csv", index_col=0, parse_dates=True)
yearly = pd.read_csv(R / "pinball_by_year_x1e4.csv", index_col=0)

INK, BLUE, ORANGE, GREY = "#1f2937", "#2563eb", "#ea580c", "#9ca3af"


def fan(ax, start, end, title):
    d = fc.loc[start:end] * 100
    ax.fill_between(d.index, d.q01, d.q99, color=BLUE, alpha=0.12, lw=0, label="1–99% band")
    ax.fill_between(d.index, d.q05, d.q95, color=BLUE, alpha=0.22, lw=0, label="5–95% band")
    ax.fill_between(d.index, d.q25, d.q75, color=BLUE, alpha=0.40, lw=0, label="25–75% band")
    breach = d.realized < d.q05
    ax.scatter(d.index[~breach], d.realized[~breach], s=6, color=INK, label="realized return")
    ax.scatter(d.index[breach], d.realized[breach], s=14, color=ORANGE, label="below 5% VaR")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel("next-day log return (%)")
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(2, 1, figsize=(10, 7.5))
fan(axes[0], "2020-01-01", "2020-12-31", "2020: bands widen as volatility rises through the COVID crash")
fan(axes[1], "2025-12-01", "2026-11-30", "Last 12 months of the test period")
axes[0].legend(loc="lower left", fontsize=8, ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(R / "fan_chart.png", dpi=150)

fig, ax = plt.subplots(figsize=(10, 4))
w = 0.27
x = range(len(yearly))
ax.bar([i - w for i in x], yearly["xgb_quantile"], w, color=BLUE, label="XGBoost quantile")
ax.bar(list(x), yearly["garch11_t"], w, color=GREY, label="GARCH(1,1)-t")
ax.bar([i + w for i in x], yearly["historical_sim_250d"], w, color="#d1d5db", label="Historical sim. (250d)")
ax.set_xticks(list(x)); ax.set_xticklabels(yearly.index, rotation=0, fontsize=8)
ax.set_ylabel("mean pinball loss (×1e-4)\nlower is better")
ax.set_title("Out-of-sample pinball loss by year", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(R / "pinball_by_year.png", dpi=150)
print("saved figures")
