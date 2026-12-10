"""Test the ranking add-ons (backtest.ranking_score) against the recommended setup, one idea at a time.

Usage: python ranking_test.py --db data/nifty250_tv.duckdb --out results/nifty250tv/ranking_test

Base = the recommended combination: 12M ROC, no stop, volatility filter (drop 10% most volatile, 63-day std),
Nifty 50 200-EMA market filter (daily), exits-only reinvestment, 12 bps per side; reviews every 45 and 15 days.
Variants change only the ranking score:
  #1 risk-adjusted 12M ROC (ROC / 1-year volatility)       #2 blend 6M + 12M ROC (z-scores averaged)
  #1+#2 NSE-style: 6M + 12M, each risk-adjusted              #3 skip the last month (12-1 momentum)
  #4 + smoothness ("frog in the pan")                        #5 + closeness to the 52-week high
  all five together
Each variant is judged the strict way: CAGR and Sharpe on the main schedule, mean and worst CAGR over 5 shifted
review schedules, each half of the period (2015-2020, 2021-2026), after tax, and with a 5 crore liquidity limit.
"""
from __future__ import annotations
import argparse
import pathlib

import numpy as np
import pandas as pd

import backtest as bt
import paths
from grid import nifty50_closes
from stoploss_backtest import load, simulate
from tax import TaxCfg

VARIANTS = {
    "base: 12M ROC": dict(lookback=252),
    "#1 risk-adjusted 12M": dict(lookback=252, risk_adjusted=True),
    "#2 blend 6M + 12M": dict(lookback=252, lookbacks="126,252"),
    "#2b blend 3M + 12M": dict(lookback=252, lookbacks="63,252"),
    "#1+#2 NSE-style (6M + 12M, risk-adj.)": dict(lookback=252, lookbacks="126,252", risk_adjusted=True),
    "#3 skip last month (12-1)": dict(lookback=252, skip=21),
    "#4 + smoothness": dict(lookback=252, smoothness=True),
    "#5 + near 52-week high": dict(lookback=252, near_high=True),
    "all five": dict(lookback=252, lookbacks="126,252", risk_adjusted=True, skip=21, smoothness=True,
                     near_high=True),
}


def cagr(r: pd.Series) -> float:
    """CAGR of a daily return series, %."""
    r = r.dropna()
    return ((1 + r).prod() ** (252 / len(r)) - 1) * 100 if len(r) else np.nan


def main():
    """CLI: run every variant x review frequency with the robustness checks; write and print the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(paths.DB_TV250))
    ap.add_argument("--out", default=str(paths.RESULTS_TV250_DIR / "ranking_test"))
    ap.add_argument("--reviews", type=int, nargs="+", default=[45, 15])
    ap.add_argument("--cost-bps", type=float, default=12.0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    close, opn, low, to = load(a.db)
    dates = close.index
    start = dates[252]
    mk = bt.market_on(dates, nifty50_closes(paths.NIFTY50_2013), bt.Cfg(market_ema=200))
    rows, daily = [], {}
    total = len(VARIANTS) * len(a.reviews)
    i = 0
    for rev in a.reviews:
        for name, kw in VARIANTS.items():
            i += 1
            print(f"\r{i}/{total} {rev}d {name:42s}", end="", flush=True)
            base = dict(cost_bps=a.cost_bps, max_vol_pctile=0.9, **kw)
            run = lambda reb, tax=None, **over: simulate(close, opn, low, to, bt.Cfg(**{**base, **over}), 0.0, reb,
                                                         mk, tax, "exits_only")
            reb0 = bt.every_n_days(dates, start, rev)
            r, turn, td = run(reb0)
            r = r[r.index >= start]
            daily[f"{rev}d | {name}"] = r
            s = bt.stats(r)
            sched = [s["CAGR"] * 100]
            for k in range(1, 5):
                rk, _, _ = run([start] + bt.every_n_days(dates, start + pd.Timedelta(days=round(rev * k / 5)), rev))
                sched.append(cagr(rk[rk.index >= start]))
            rt, _, _ = run(reb0, TaxCfg())
            rl, _, _ = run(reb0, min_adtv_cr=5.0)
            rows.append({
                "review_days": rev, "variant": name,
                "CAGR_%": round(s["CAGR"] * 100, 1), "Sharpe": round(s["Sharpe(rf=0)"], 2),
                "MaxDD_%": round(s["MaxDD"] * 100, 1),
                "CAGR_mean_5_schedules_%": round(np.mean(sched), 1), "CAGR_worst_schedule_%": round(min(sched), 1),
                "CAGR_2015_2020_%": round(cagr(r[r.index.year <= 2020]), 1),
                "CAGR_2021_2026_%": round(cagr(r[r.index.year >= 2021]), 1),
                "CAGR_after_tax_%": round(cagr(rt[rt.index >= start]), 1),
                "CAGR_min_ADTV_5cr_%": round(cagr(rl[rl.index >= start]), 1),
                "annual_turnover_x": round(turn[turn.index >= start].sum() / (len(r) / 252), 1),
                "max_stock_weight_%": round(td.attrs["max_weight"] * 100, 1),
            })
    print()
    df = pd.DataFrame(rows)
    for rev in a.reviews:                                      # change vs the base, same review frequency
        b = df[(df.review_days == rev) & (df.variant == "base: 12M ROC")].iloc[0]
        m = df.review_days == rev
        for c in ["CAGR_mean_5_schedules_%", "CAGR_2015_2020_%", "CAGR_2021_2026_%", "CAGR_after_tax_%",
                  "CAGR_min_ADTV_5cr_%"]:
            df.loc[m, "vs_base_" + c.replace("CAGR_", "").replace("_%", "")] = (df.loc[m, c] - b[c]).round(1)
        df.loc[m, "vs_base_Sharpe"] = (df.loc[m, "Sharpe"] - b["Sharpe"]).round(2)
    vs = [c for c in df.columns if c.startswith("vs_base_") and c != "vs_base_Sharpe"]
    df["passes_strict_test"] = (df[vs] > 0).all(axis=1) & (df["vs_base_Sharpe"] >= 0)
    df.loc[df.variant == "base: 12M ROC", "passes_strict_test"] = np.nan
    df.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "daily_returns.csv")
    pd.set_option("display.width", 250)
    print(df.drop(columns=vs).to_string(index=False))
    print("\npasses_strict_test = better than the base on mean-of-5-schedules CAGR, both halves, after tax, "
          "with the 5 cr liquidity limit, and Sharpe not lower.")
    print(f"-> {out}/summary.csv, daily_returns.csv")


if __name__ == "__main__":
    main()
