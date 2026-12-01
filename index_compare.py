"""Daily out/under-performance of the momentum strategy vs the Nifty 500 index.

Usage: python index_compare.py --cost-bps 12 --out results/index_compare
       python index_compare.py --db data/nifty500_10y.duckdb --out results/10y/index_compare

The index is Yahoo Finance ^CRSLDX (Nifty 500 price index, no dividends), cached in data/. Both series are
close-to-close daily returns on the same NSE trading days. The main dataset has no dividends either, so it
is like-for-like; the 10-year Yahoo dataset includes dividends (a ~1-1.5%/yr edge for the strategy).
Needs yfinance for the first download (pip install yfinance).
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

import backtest as bt
import ingest
import paths

INDEX_TICKER = ingest.INDEX_TICKERS["nifty500"]     # ^CRSLDX: Nifty 500 on Yahoo Finance
INDEX_CSV = ingest.index_csv("nifty500")


def load_index(refresh: bool = False) -> pd.Series:
    """Nifty 500 daily closes from the local cache; download from Yahoo if missing or refresh=True."""
    return ingest.load_index("nifty500", refresh)


def align(strat_ret: pd.Series, index_close: pd.Series) -> pd.DataFrame:
    """Daily returns of both over the same intervals: the index's trading days inside the strategy period.
    A day the strategy has but the index series lacks (Yahoo misses some NSE sessions) is folded into the
    next index day, which is fair because that index close already includes the missing day's move."""
    wealth = (1 + strat_ret.fillna(0.0)).cumprod()
    dates = index_close.index[(index_close.index >= strat_ret.index[0]) & (index_close.index <= strat_ret.index[-1])]
    w = wealth.reindex(dates, method="ffill")
    s = w.pct_change()
    s.iloc[0] = w.iloc[0] - 1                       # wealth starts at 1 the close before the first day
    i = index_close.pct_change().reindex(dates)
    return pd.DataFrame({"strategy": s, "nifty500": i}).dropna()


def streaks(flags: pd.Series) -> tuple[int, pd.Timestamp, pd.Timestamp]:
    """Longest run of True in a boolean series: (length, start date, end date)."""
    best, cur, cur_start = 0, 0, None
    best_range = (None, None)
    for d, f in flags.items():
        if f:
            cur, cur_start = (cur + 1, cur_start if cur else d)
            if cur > best:
                best, best_range = cur, (cur_start, d)
        else:
            cur = 0
    return best, best_range[0], best_range[1]


def relative_drawdown(strat: pd.Series, idx: pd.Series) -> dict:
    """Worst stretch of falling behind the index: strategy wealth / index wealth, peak to trough to recovery."""
    rel = (1 + strat).cumprod() / (1 + idx).cumprod()
    dd = rel / rel.cummax() - 1
    trough = dd.idxmin()
    peak = rel.loc[:trough].idxmax()
    after = rel.loc[trough:]
    rec = after[after >= rel.loc[peak]]
    recovery = rec.index[0] if len(rec) else None
    return {"worst_relative_drawdown_%": round(float(dd.min()) * 100, 1), "peak": str(peak.date()),
            "trough": str(trough.date()), "recovered": str(recovery.date()) if recovery is not None else "not yet",
            "months_behind": round(((recovery or rel.index[-1]) - peak).days / 30.44, 1)}


def compare(strat: pd.Series, idx: pd.Series) -> tuple[dict, pd.DataFrame]:
    """All out/under-performance statistics for two aligned daily return series."""
    ex = strat - idx
    out_days, under_days = ex[ex > 0], ex[ex < 0]
    up, down = idx > 0, idx < 0
    beta = float(np.cov(strat, idx)[0, 1] / idx.var())
    alpha = float((strat.mean() - beta * idx.mean()) * 252)
    te = float(ex.std() * np.sqrt(252))
    m = pd.DataFrame({"s": strat, "i": idx})
    monthly = (1 + m).groupby([m.index.year, m.index.month]).prod() - 1
    yearly = (1 + m).groupby(m.index.year).prod() - 1
    s_st, i_st = bt.stats(strat), bt.stats(idx)
    win_streak, ws0, ws1 = streaks(ex > 0)
    lose_streak, ls0, ls1 = streaks(ex < 0)
    top_out, top_under = ex.nlargest(3), ex.nsmallest(3)
    res = {
        "period": {"start": str(strat.index[0].date()), "end": str(strat.index[-1].date()), "days": len(ex)},
        "cagr_%": {"strategy": round(s_st["CAGR"] * 100, 1), "nifty500": round(i_st["CAGR"] * 100, 1),
                   "gap_pts": round((s_st["CAGR"] - i_st["CAGR"]) * 100, 1)},
        "max_drawdown_%": {"strategy": round(s_st["MaxDD"] * 100, 1), "nifty500": round(i_st["MaxDD"] * 100, 1)},
        "daily": {
            "outperform_days_%": round(len(out_days) / len(ex) * 100, 1),
            "underperform_days_%": round(len(under_days) / len(ex) * 100, 1),
            "avg_gap_when_ahead_%": round(out_days.mean() * 100, 2),
            "avg_gap_when_behind_%": round(under_days.mean() * 100, 2),
            "median_daily_gap_%": round(ex.median() * 100, 3),
            "best_days_vs_index": {str(d.date()): round(v * 100, 2) for d, v in top_out.items()},
            "worst_days_vs_index": {str(d.date()): round(v * 100, 2) for d, v in top_under.items()},
            "longest_ahead_streak_days": [win_streak, str(ws0.date()), str(ws1.date())],
            "longest_behind_streak_days": [lose_streak, str(ls0.date()), str(ls1.date())],
        },
        "when_index_rises": {
            "days": int(up.sum()), "strategy_avg_%": round(strat[up].mean() * 100, 3),
            "index_avg_%": round(idx[up].mean() * 100, 3), "strategy_beats_index_%": round((ex[up] > 0).mean() * 100, 1),
            "upside_capture_%": round(strat[up].mean() / idx[up].mean() * 100, 1)},
        "when_index_falls": {
            "days": int(down.sum()), "strategy_avg_%": round(strat[down].mean() * 100, 3),
            "index_avg_%": round(idx[down].mean() * 100, 3), "strategy_beats_index_%": round((ex[down] > 0).mean() * 100, 1),
            "downside_capture_%": round(strat[down].mean() / idx[down].mean() * 100, 1)},
        "risk_vs_index": {"beta": round(beta, 2), "alpha_annual_%": round(alpha * 100, 1),
                          "correlation": round(float(strat.corr(idx)), 2), "tracking_error_%": round(te * 100, 1),
                          "information_ratio": round(float(ex.mean() * 252 / te), 2)},
        "longer_horizons": {
            "months_beating_index_%": round(float((monthly.s > monthly.i).mean() * 100), 1),
            "years_beating_index": f"{int((yearly.s > yearly.i).sum())} of {len(yearly)}"},
        "relative_drawdown": relative_drawdown(strat, idx),
    }
    yearly_tbl = (yearly * 100).rename(columns={"s": "strategy_%", "i": "nifty500_%"})
    yearly_tbl["gap_pts"] = yearly_tbl["strategy_%"] - yearly_tbl["nifty500_%"]
    yearly_tbl["days_ahead_%"] = (ex > 0).groupby(ex.index.year).mean() * 100
    return res, yearly_tbl.round(1)


def main():
    """CLI: run the strategy, align it with the Nifty 500 index, print and save the comparison."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(paths.DB))
    ap.add_argument("--cost-bps", type=float, default=12.0)
    ap.add_argument("--max-vol-pctile", type=float, default=1.0, help="volatility filter, 1.0 = off")
    ap.add_argument("--out", default=str(paths.RESULTS_DIR / "index_compare"))
    ap.add_argument("--refresh-index", action="store_true", help="re-download the index from Yahoo")
    a = ap.parse_args()

    px, to = bt.load_panel(a.db)
    out, _ = bt.run(px, to, bt.Cfg(cost_bps=a.cost_bps, max_vol_pctile=a.max_vol_pctile))
    index_close = load_index(a.refresh_index)
    df = align(out["net"], index_close)
    missing = len(out) - len(df)
    check = (1 + df["strategy"]).prod() / (1 + out["net"].fillna(0)).prod() - 1
    assert abs(check) < 1e-9, f"alignment changed the strategy's total return by {check:.2e}"
    res, yearly = compare(df["strategy"], df["nifty500"])
    res["config"] = {"db": pathlib.Path(a.db).name, "cost_bps": a.cost_bps, "max_vol_pctile": a.max_vol_pctile,
                     "index": f"{INDEX_TICKER} (price index, no dividends)", "strategy_days_folded_into_next_index_day": missing}

    d = pathlib.Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    df.assign(gap=df.strategy - df.nifty500).to_csv(d / "daily_vs_nifty500.csv")
    yearly.to_csv(d / "yearly_vs_nifty500.csv")
    (d / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("\nYear by year (%):\n" + yearly.to_string())
    print(f"\n-> {d}/")


if __name__ == "__main__":
    main()
