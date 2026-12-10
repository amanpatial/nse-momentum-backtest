"""Full parameter grid for the momentum strategy on one database, all runs on the same period.

Usage: python grid.py --db data/nifty250_tv.duckdb --cost-bps 12 --out results/nifty250tv/grid

Grid (4 x 3 x 3 x 2 x 2 = 144 runs), every other rule as in backtest.py (ROC rank, top 20,
keep to rank 30, liquidity filter, equal weight reset at each review):
  lookback      ROC over 3M / 6M / 9M / 12M        = 63 / 126 / 189 / 252 trading days
  review        every 15 / 30 / 45 calendar days   (first trading day on/after each date)
  stop-loss     none / 20% / 25% below entry       (intraday low, gap fills at the open)
  volatility    without / with the volatility filter: drop the 10% most volatile liquid stocks before ranking.
                --vol-def std63 (default): std of daily returns over 63 trading days; tv_month: TradingView screener
                "Volatility 1M" (mean daily (high-low)/low % over 30 calendar days)
  market filter none / Nifty 50 daily close vs its 200-day EMA (below = sell all, hold cash at
                cash_rate; back above = buy the current top 20 at that close)
Engine: stoploss_backtest.simulate (share holdings, costs on every rupee traded).
Reinvestment (--reinvest, default exits_only): holdings that stay are never trimmed or topped up; profit is booked
only on an exit (rank below 30 / ineligible, stop-loss, market filter) and that cash is split equally across the new
entrants. equal_weight resets every holding to 1/20 of equity at each review instead.
After tax: every run is repeated with Indian capital gains tax (tax.py: STCG 20%, LTCG 12.5% above Rs 1.25 lakh,
4% cess, FIFO lots, loss set-off and carry-forward, paid from the portfolio each financial year) ->
*_after_tax columns and daily_returns_after_tax.csv. Benchmarks pay LTCG once at the end. --no-tax skips this.
All runs start on the first review date where a 12M signal exists, so they cover the same period.
"""
from __future__ import annotations
import argparse
import itertools
import pathlib

import pandas as pd

import backtest as bt
from backtest import every_n_days
import paths
from stoploss_backtest import load, simulate
from tax import TaxCfg


LOOKBACK = {"3M": 63, "6M": 126, "9M": 189, "12M": 252}
REVIEW_DAYS = [15, 30, 45]
STOPS = [0.0, 0.20, 0.25]
VOL = {"without": 1.0, "with": 0.9}
VOL_DEFS = {   # --vol-def: how "volatility" is measured for the filter -> (vol_freq, vol_window)
    "tv_month": ("tv_month", 63),   # TradingView screener Volatility M: mean daily (high-low)/low %, 30 calendar days
    "tv_week": ("tv_week", 63),     # TradingView screener Volatility W: same over 7 calendar days
    "std63": ("daily", 63),         # std of daily returns over 63 trading days, annualised (README section 6.5)
}
MARKET = ["none", "nifty50_200ema"]


def run_name(lb, rev, stop, vol, mkt) -> str:
    """Short id for one grid cell, e.g. 6M_30d_stop20_vol_mkt."""
    return (f"{lb}_{rev}d_{'nostop' if stop == 0 else f'stop{int(round(stop * 100))}'}"
            f"{'_vol' if vol == 'with' else ''}{'_mkt' if mkt != 'none' else ''}")


def nifty50_closes(path) -> pd.Series:
    """Nifty 50 daily closes from path; downloads ^NSEI from 2013 with yfinance if the file is missing
    (2013 start gives the 200-day EMA a full warm-up before the first 2015 review)."""
    path = pathlib.Path(path)
    if not path.exists():
        import yfinance as yf
        d = yf.download("^NSEI", start="2013-01-01", auto_adjust=False, progress=False)
        c = d["Close"].squeeze().dropna().rename("nifty50")
        c.index.name = "date"
        c.to_csv(path)
        print(f"saved {path} ({len(c)} days)")
    return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].sort_index()


def main():
    """CLI: run every grid cell, write summary / daily returns / trades, print the top results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--index-csv", default=str(paths.NIFTY50_2013),
                    help="date,<close> CSV of the Nifty 50 for the market filter (downloaded if missing)")
    ap.add_argument("--cost-bps", type=float, default=12.0)
    ap.add_argument("--cash-rate", type=float, default=0.06, help="annual return on cash while the filter is off")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stcg", type=float, default=0.20, help="short-term capital gains tax rate")
    ap.add_argument("--ltcg", type=float, default=0.125, help="long-term capital gains tax rate")
    ap.add_argument("--cess", type=float, default=0.04, help="cess on the tax")
    ap.add_argument("--capital-inr", type=float, default=1e7, help="starting capital (scales the LTCG exemption)")
    ap.add_argument("--no-tax", action="store_true", help="skip the after-tax runs")
    ap.add_argument("--vol-def", choices=list(VOL_DEFS), default="std63",
                    help="volatility measure for the filter: std63 (default) = std of daily returns over 63 trading "
                         "days; tv_month / tv_week = TradingView screener 'Volatility 1M / 1W' (README section 6.12)")
    ap.add_argument("--reinvest", choices=["exits_only", "equal_weight"], default="exits_only",
                    help="exits_only (default): winners are never trimmed, only exit cash buys new entrants; "
                         "equal_weight: reset every holding to equal weight at each review")
    a = ap.parse_args()
    tax = None if a.no_tax else TaxCfg(stcg_rate=a.stcg, ltcg_rate=a.ltcg, cess=a.cess, capital_inr=a.capital_inr)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    close, opn, low, to = load(a.db)
    vol_freq, vol_window = VOL_DEFS[a.vol_def]
    high = bt.load_high_low(a.db)[0] if vol_freq in bt.TV_VOL_DAYS else None
    dates = close.index
    start = dates[max(LOOKBACK.values())]                      # first date with a 12M signal
    nifty = nifty50_closes(a.index_csv)
    mkt_on = bt.market_on(dates, nifty, bt.Cfg(market_ema=200, market_check="daily"))
    schedules = {n: every_n_days(dates, start, n) for n in REVIEW_DAYS}

    rows, daily, daily_tax, trades = [], {}, {}, []
    grid = list(itertools.product(LOOKBACK, REVIEW_DAYS, STOPS, VOL, MARKET))
    for i, (lb, rev, stop, vol, mkt) in enumerate(grid, 1):
        name = run_name(lb, rev, stop, vol, mkt)
        cfg = bt.Cfg(lookback=LOOKBACK[lb], cost_bps=a.cost_bps, max_vol_pctile=VOL[vol], cash_rate=a.cash_rate,
                     vol_freq=vol_freq, vol_window=vol_window)
        ret, turn, td = simulate(close, opn, low, to, cfg, stop, schedules[rev],
                                 mkt_on if mkt != "none" else None, reinvest=a.reinvest, high=high)
        ret, turn = ret[ret.index >= start], turn[turn.index >= start]
        daily[name] = ret
        trades.append(td.assign(run=name))
        closed = td[td["sell_date"].notna()]
        rows.append({
            "run": name, "lookback": lb, "review_days": rev,
            "stop_loss": "none" if stop == 0 else f"{int(round(stop * 100))}%",
            "vol_filter": vol, "market_filter": mkt, **bt.stats_row(ret),
            "trades": len(td), "win_rate_%": round((closed.net_pnl_pct > 0).mean() * 100, 1),
            "avg_hold_days": round(closed.holding_days.mean()),
            "annual_turnover_x": round(turn.sum() / (len(ret) / 252), 2),
            "stop_exits": int((td["exit_reason"] == "stop").sum()),
            "market_exits": int((td["exit_reason"] == "market filter").sum()),
            "max_stock_weight_%": round(td.attrs["max_weight"] * 100, 1),
            "avg_top_stock_weight_%": round(td.attrs["avg_max_weight"] * 100, 1),
            "reinvest": a.reinvest, "vol_definition": a.vol_def,
        })
        if tax:                                                # same run, capital gains tax paid each year
            rt, _, tdt = simulate(close, opn, low, to, cfg, stop, schedules[rev],
                                  mkt_on if mkt != "none" else None, tax, a.reinvest, high)
            rt = rt[rt.index >= start]
            daily_tax[name] = rt
            st = bt.stats_row(rt)
            rows[-1].update({"CAGR_after_tax_%": st["CAGR_%"], "Sharpe_after_tax": st["Sharpe"],
                             "MaxDD_after_tax_%": st["MaxDD_%"], "1cr_after_tax_cr": st["1cr_becomes_cr"],
                             "tax_paid_cr": round(float(tdt.attrs["tax_log"]["tax"].sum()), 2),
                             "tax_drag_pts": round(rows[-1]["CAGR_%"] - st["CAGR_%"], 1)})
        print(f"\r{i}/{len(grid)} {name:32s}", end="", flush=True)
    print()

    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    d = pd.DataFrame(daily)
    d["equal_weight_universe"] = close.ffill(limit=5).pct_change(fill_method=None).mean(axis=1).reindex(d.index)
    d["nifty50_price_index"] = nifty.reindex(d.index, method="ffill").pct_change()
    d.to_csv(out / "daily_returns.csv")
    pd.concat(trades, ignore_index=True).to_csv(out / "trades_all_runs.csv", index=False)
    eqy = (1 + d.fillna(0.0)).cumprod()
    eqy.groupby(eqy.index.year).last().round(2).T.to_csv(out / "year_end_value_per_1cr.csv")
    bench = pd.DataFrame([{"run": c, **bt.stats_row(d[c])} for c in ["equal_weight_universe", "nifty50_price_index"]])
    if tax:
        dt = pd.DataFrame(daily_tax)
        dt.to_csv(out / "daily_returns_after_tax.csv")
        # buy & hold pays LTCG once, when sold on the last day (gain above the exemption)
        for c in ["equal_weight_universe", "nifty50_price_index"]:
            v = float((1 + d[c].fillna(0.0)).prod())
            v_after = v - max(v - 1 - tax.ltcg_exemption_inr / tax.capital_inr, 0) * tax.ltcg_rate * (1 + tax.cess)
            bench.loc[bench["run"] == c, "CAGR_after_tax_%"] = round((v_after ** (252 / len(d)) - 1) * 100, 1)
            bench.loc[bench["run"] == c, "1cr_after_tax_cr"] = round(v_after, 2)
    bench.to_csv(out / "benchmarks.csv", index=False)

    pd.set_option("display.width", 200)
    show = ["run", "CAGR_%", "Vol_%", "Sharpe", "MaxDD_%", "1cr_becomes_cr", "trades", "annual_turnover_x"]
    print(f"Period {d.index[0].date()} to {d.index[-1].date()} ({len(d) / 252:.2f} yrs), "
          f"{a.cost_bps} bps per side, {len(grid)} runs -> {out}")
    print("\nBenchmarks:\n" + bench.to_string(index=False))
    print("\nTop 15 by CAGR:\n" + summ.nlargest(15, "CAGR_%")[show].to_string(index=False))
    print("\nTop 15 by Sharpe:\n" + summ.nlargest(15, "Sharpe")[show].to_string(index=False))
    if tax:
        cols = ["run", "CAGR_%", "CAGR_after_tax_%", "tax_drag_pts", "Sharpe_after_tax", "MaxDD_after_tax_%",
                "1cr_after_tax_cr", "tax_paid_cr"]
        print("\nTop 15 after tax:\n" + summ.nlargest(15, "CAGR_after_tax_%")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
