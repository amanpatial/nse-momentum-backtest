"""Detailed, chart-checkable trade log for one grid combination (e.g. the recommended one).

Usage: python trade_report.py --run 12M_45d_nostop_vol_mkt
       python trade_report.py --run 12M_15d_nostop_vol --vol-def std63 --capital-inr 1e7

Writes to <out> (default results/nifty250tv/grid/trades_detail/):
  trades_<run>.csv   one row per trade: stock, TradingView symbol, entry/exit date and price, shares, Rs invested,
                     return %, Rs profit, exit reason, rank and volatility at entry, holding days
  summary_<run>.csv  CAGR, Sharpe, drawdown, Rs 1 cr outcome, win rate, best/worst trade, and a reconciliation
                     (start capital + trade profits + cash interest = final value)
  yearly_<run>.csv   portfolio return and value at each year-end

How to check a trade on TradingView: open the chart of the TradingView symbol (daily), find entry_date and exit_date;
the prices used are that day's CLOSE (TradingView's split-adjusted data, same source as the backtest).
Stop-loss exits fill at the stop price (or the open on a gap). Same engine and settings as grid.py.
"""
from __future__ import annotations
import argparse
import pathlib
import re

import numpy as np
import pandas as pd

import backtest as bt
import paths
from grid import LOOKBACK, VOL, VOL_DEFS, nifty50_closes
from stoploss_backtest import load, simulate

RUN = re.compile(r"^(3M|6M|9M|12M)_(\d+)d_(nostop|stop(\d+))(_vol)?(_mkt)?$")


def parse_run(name: str) -> dict:
    """'12M_45d_nostop_vol_mkt' -> settings dict."""
    m = RUN.match(name)
    if not m:
        raise ValueError(f"run must look like 12M_45d_nostop_vol_mkt, got {name!r}")
    return {"lookback": m.group(1), "review_days": int(m.group(2)),
            "stop": int(m.group(4)) / 100 if m.group(4) else 0.0,
            "vol": "with" if m.group(5) else "without", "market": bool(m.group(6))}


def tv_symbols(src=paths.TV250_SRC) -> dict:
    """Backtest symbol -> TradingView chart symbol (e.g. BAJAJ-AUTO -> NSE:BAJAJ_AUTO), from the export file names."""
    out = {}
    for f in pathlib.Path(src).glob("*, 1D.csv"):
        m = re.match(r"^(NSE|BSE)_DLY_(.+), 1D\.csv$", f.name)
        if m:
            out[m.group(2).replace("_", "-")] = f"{m.group(1)}:{m.group(2)}"
    return out


def last_bar(close: pd.DataFrame, sym: str, d) -> object:
    """Date of the last actual price bar on or before d (differs from d when the stock had no bar that day)."""
    col = close[sym].loc[:d].dropna() if sym in close else pd.Series(dtype=float)
    return col.index[-1].date() if len(col) else None


def detailed(db: str, run: str, vol_def: str = "std63", cost_bps: float = 12.0, capital_inr: float = 1e7,
             reinvest: str = "exits_only", index_csv=paths.NIFTY50_2013):
    """Run one combination exactly as grid.py does; return (trades, summary, yearly) DataFrames."""
    p = parse_run(run)
    close, opn, low, to = load(db)
    dates = close.index
    start = dates[max(LOOKBACK.values())]
    vol_freq, vol_window = VOL_DEFS[vol_def]
    high, low_hl = bt.load_high_low(db)
    cfg = bt.Cfg(lookback=LOOKBACK[p["lookback"]], cost_bps=cost_bps, max_vol_pctile=VOL[p["vol"]],
                 vol_freq=vol_freq, vol_window=vol_window)
    mk = bt.market_on(dates, nifty50_closes(index_csv), bt.Cfg(market_ema=200)) if p["market"] else None
    ret, turn, td = simulate(close, opn, low, to, cfg, p["stop"], bt.every_n_days(dates, start, p["review_days"]),
                             mk, None, reinvest, high if vol_freq in bt.TV_VOL_DAYS else None)
    ret = ret[ret.index >= start]
    c = cost_bps / 1e4
    last = dates[-1]
    tv1m = bt.tv_volatility(high, low_hl, 30)
    std63 = close.ffill(limit=5).pct_change(fill_method=None).rolling(63, min_periods=50).std() * np.sqrt(252)
    sym_tv = tv_symbols()

    t = td.copy()
    is_open = t["sell_date"].isna()
    entry_date = pd.to_datetime(t["ranking_date"])                    # signal + fill at this day's close
    exit_date = pd.to_datetime(t["exit_rank_date"]).fillna(pd.to_datetime(t["sell_date"])).fillna(last)
    shares = t["shares"].astype(float) * capital_inr
    invested = t["invested"].astype(float) * capital_inr
    exit_px = t["exit_price"].astype(float)
    proceeds = np.where(is_open, shares * exit_px, shares * exit_px * (1 - c))   # open: marked, no sell cost yet
    profit = proceeds - invested
    days = (exit_date - entry_date).dt.days
    net_ret = profit / invested
    look = lambda f, d, s: [f.at[x, y] if (x in f.index and y in f.columns) else np.nan for x, y in zip(d, s)]
    out = pd.DataFrame({
        "trade_no": np.arange(1, len(t) + 1),
        "symbol": t["symbol"],
        "tradingview_symbol": [sym_tv.get(s, f"NSE:{s}") for s in t["symbol"]],
        "status": np.where(is_open, "OPEN", "closed"),
        "entry_date": entry_date.dt.date,
        "entry_price_close": t["entry_price"].round(2),
        "entry_rank": t["entry_rank"],
        f"entry_ROC_{p['lookback']}_%": t["entry_3m_return_pct"].round(1),
        "entry_volatility_63d_%_year": (np.array(look(std63, entry_date, t["symbol"])) * 100).round(1),
        "entry_TradingView_vol_1M_%_day": np.round(look(tv1m, entry_date, t["symbol"]), 2),
        "shares": shares.round(2),
        "invested_rs": invested.round(0),
        "portfolio_value_at_entry_rs": (t["portfolio_value_at_entry"].astype(float) * capital_inr).round(0),
        "weight_at_entry_%": (t["invested"] / t["portfolio_value_at_entry"] * 100).astype(float).round(2),
        "exit_date": exit_date.dt.date,
        "exit_price": exit_px.round(2),
        "exit_price_from_date": [last_bar(close, sym, d) for sym, d in zip(t["symbol"], exit_date)],
        "exit_price_type": np.where(is_open, "last close (still held)",
                                    np.where(t["exit_reason"] == "stop", "stop level / open on a gap", "close")),
        "exit_reason": t["exit_reason"].str.replace(r"OPEN \(marked at .*\)", "still held", regex=True),
        "exit_rank": t["exit_rank"],
        "holding_days": days,
        "price_return_%": ((exit_px / t["entry_price"] - 1) * 100).round(2),
        "net_return_%_after_costs": (net_ret * 100).round(2),
        "profit_rs": np.round(profit, 0),
        "annualised_return_%": np.where(days >= 30, ((1 + net_ret) ** (365 / days.clip(lower=1)) - 1) * 100,
                                        np.nan).round(1),
    })
    out = out.sort_values(["entry_date", "entry_rank"]).reset_index(drop=True)
    out["trade_no"] = np.arange(1, len(out) + 1)

    eq = (1 + ret).cumprod() * capital_inr
    s = bt.stats(ret)
    closed = out[out.status == "closed"]
    final = float(eq.iloc[-1])
    interest = td.attrs["cash_interest"] * capital_inr                  # tracked by the engine, not a residual
    stop_txt = "none" if not p["stop"] else "{:.0%}".format(p["stop"])
    summary = pd.DataFrame([
        ("run", run), ("settings", f"ROC {p['lookback']}, review every {p['review_days']} days, "
                                   f"stop {stop_txt}, vol filter {p['vol']} "
                                   f"({vol_def}), market filter {'Nifty 50 > 200 EMA' if p['market'] else 'none'}, "
                                   f"reinvest {reinvest}, cost {cost_bps:g} bps per side"),
        ("period", f"{ret.index[0].date()} to {ret.index[-1].date()} ({len(ret) / 252:.2f} years)"),
        ("CAGR_%", round(s["CAGR"] * 100, 2)), ("Sharpe", round(s["Sharpe(rf=0)"], 2)),
        ("max_drawdown_%", round(s["MaxDD"] * 100, 1)), ("volatility_%", round(s["Vol"] * 100, 1)),
        ("start_capital_rs", round(capital_inr)), ("final_value_rs", round(final)),
        ("trades_total", len(out)), ("trades_closed", len(closed)), ("trades_open", int((out.status == "OPEN").sum())),
        ("win_rate_%_closed", round((closed["profit_rs"] > 0).mean() * 100, 1)),
        ("avg_win_%", round(closed.loc[closed.profit_rs > 0, "net_return_%_after_costs"].mean(), 2)),
        ("avg_loss_%", round(closed.loc[closed.profit_rs <= 0, "net_return_%_after_costs"].mean(), 2)),
        ("best_trade", f"{closed.loc[closed['net_return_%_after_costs'].idxmax(), 'symbol']} "
                       f"{closed['net_return_%_after_costs'].max():.1f}%"),
        ("worst_trade", f"{closed.loc[closed['net_return_%_after_costs'].idxmin(), 'symbol']} "
                        f"{closed['net_return_%_after_costs'].min():.1f}%"),
        ("avg_holding_days_closed", round(closed["holding_days"].mean())),
        ("profit_closed_trades_rs", round(closed["profit_rs"].sum())),
        ("profit_open_trades_rs (marked at last close)", round(out.loc[out.status == "OPEN", "profit_rs"].sum())),
        ("cash_interest_while_out_of_market_rs", round(interest)),
        ("check: start + closed + open + interest", round(capital_inr + out["profit_rs"].sum() + interest)),
        ("check: difference from final value_rs", round(capital_inr + out["profit_rs"].sum() + interest - final)),
        ("exits_by_reason", "; ".join(f"{k}: {v}" for k, v in
                                      closed["exit_reason"].str.split(" \\(").str[0].value_counts().items())),
        ("price_note", "entry/exit prices are the daily CLOSE on entry_date/exit_date (TradingView split-adjusted); "
                       "if the stock had no bar that day, the last close before it (date in exit_price_from_date)"),
    ], columns=["item", "value"])
    ye = eq.groupby(eq.index.year).last()
    yearly = pd.DataFrame({"year": ye.index, "value_rs": ye.round(0).values,
                           "return_%": (ye.pct_change().fillna(ye.iloc[0] / capital_inr - 1) * 100).round(1).values})
    return out, summary, yearly


def main():
    """CLI: write the detailed trade log, summary and yearly table for one combination."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(paths.DB_TV250))
    ap.add_argument("--run", default="12M_45d_nostop_vol_mkt")
    ap.add_argument("--vol-def", choices=list(VOL_DEFS), default="std63")
    ap.add_argument("--cost-bps", type=float, default=12.0)
    ap.add_argument("--capital-inr", type=float, default=1e7)
    ap.add_argument("--reinvest", choices=["exits_only", "equal_weight"], default="exits_only")
    ap.add_argument("--out", default=str(paths.RESULTS_TV250_DIR / "grid" / "trades_detail"))
    a = ap.parse_args()
    trades, summary, yearly = detailed(a.db, a.run, a.vol_def, a.cost_bps, a.capital_inr, a.reinvest)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trades.to_csv(out / f"trades_{a.run}.csv", index=False)
    summary.to_csv(out / f"summary_{a.run}.csv", index=False)
    yearly.to_csv(out / f"yearly_{a.run}.csv", index=False)
    print(summary.to_string(index=False))
    print("\n" + yearly.to_string(index=False))
    print(f"\n-> {out}/trades_{a.run}.csv ({len(trades)} trades), summary_{a.run}.csv, yearly_{a.run}.csv")


if __name__ == "__main__":
    main()
