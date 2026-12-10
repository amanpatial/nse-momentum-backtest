"""Momentum backtest with an optional fixed stop-loss, simulated with real share holdings.

Usage: python stoploss_backtest.py --cost-bps 12 --stops 0 0.20 0.25 --out results/stoploss

Rules = backtest.py (3M rank, top 20, keep to rank 30, month-end review, liquidity filter) plus:
  * Stop: exit when the day's LOW touches entry_price * (1 - stop). Fill at the stop price, or at the
    OPEN if the stock gaps below the stop. Entry price = rank-date close (same as backtest.py).
  * Cash from a stop stays idle until the next month-end review.
  * Re-entry: a stopped stock is no longer held, so at the next review it can be bought again under
    the base rule (it must be in the top 20 and there must be a free slot).
  * Positions are share holdings that drift with price between reviews; every review resets all
    holdings to equal weight (1/top_n of equity). Costs are charged on every rupee traded.
stop = 0 runs the same engine with no stop (the like-for-like baseline).
"""
from __future__ import annotations
import argparse
import pathlib
from dataclasses import dataclass

import duckdb
import pandas as pd

import backtest as bt
import paths
from tax import TaxBook, TaxCfg, fy_of


@dataclass(frozen=True)
class LiquidCfg:
    """Profit skim to a liquid fund and drawdown refill (checked on scheduled review days only).
    Performance is measured on a unitised NAV of the trading portfolio (stocks + trading cash), so money moving to or
    from the liquid fund is not counted as profit or loss.
      * Skim: when NAV >= (1 + skim_step) x the skim level (start = 1.0), move skim_frac of the profit since that
        level to the liquid fund; that NAV becomes the new level (a ladder: +10%, then +10% above that, ...).
        skim_from_low (default True): in a fall, the skim level follows the NAV down to the lowest review NAV, so
        profit booking restarts at +10% from the low instead of waiting for a new all-time high.
      * Refill: at a fall of dd_step, move refill1 of the liquid balance back; at 2 x dd_step, move refill2 of what is
        left (1.0 = all). Split equally across the current holdings (top-ups). The fall is measured from
        dd_from = "last_skim" (default): the NAV where profit was last booked (start = 1.0), re-armed at every skim;
        or "peak": the highest NAV seen at reviews, re-armed at a new peak.
      * source "pro_rata": raise the skim by selling the same % of every holding (after the review's buys);
        "exit_cash": take it only from cash freed by exits at that review (before buying entrants); any shortfall
        stays due until a later review.
      * The liquid fund earns rate a year (None = cfg.cash_rate)."""
    skim_step: float = 0.10
    skim_frac: float = 0.10
    dd_step: float = 0.10
    refill1: float = 0.5
    refill2: float = 1.0
    source: str = "pro_rata"
    rate: float | None = None
    skim_from_low: bool = True
    dd_from: str = "last_skim"


def load(db):
    """Load adjusted close, open, low and traded value from DuckDB as date x symbol tables."""
    con = duckdb.connect(db, read_only=True)
    df = con.execute("select date, symbol, adj_open, adj_low, adj_close, turnover from ohlc").df()
    con.close()
    piv = lambda c: df.pivot(index="date", columns="symbol", values=c).sort_index()
    return piv("adj_close"), piv("adj_open"), piv("adj_low"), piv("turnover")


REINVEST = ("equal_weight", "exits_only")


def simulate(close, opn, low, to, cfg: bt.Cfg, stop: float, reb_dates=None, market=None, tax: TaxCfg | None = None,
             reinvest: str = "equal_weight", high=None, liquid: LiquidCfg | None = None):
    """Share-based momentum backtest with an optional stop-loss; returns daily returns, turnover, trades.
    reb_dates: optional review dates; default = bt.review_dates (month-ends, or every cfg.review_days days).
    market: optional bool Series by date (True = market filter allows stocks, judged at that close).
      On a close where it is False, everything is sold at the close and cash earns cfg.cash_rate;
      reviews while it is False buy nothing. On the first close it is True again, a fresh review
      (current ranks) buys back in, and the normal review schedule continues.
    tax: optional TaxCfg; Indian capital gains tax on realised gains (FIFO lots, see tax.py) is paid from the
      portfolio after each financial year, so less is reinvested. The per-year tax log is in td.attrs["tax_log"]
      (Rs crore for tax.capital_inr of starting capital) and the total in td.attrs["tax_paid"] (portfolio units).
    reinvest: "equal_weight" (default): every review resets ALL holdings to 1/top_n of equity, so winners are trimmed
      and laggards topped up. "exits_only": holdings that stay are never trimmed or topped up; profit is booked only
      on an exit (rank below the buffer / ineligible, stop-loss, market filter), and the cash from exits (plus any idle
      cash) is split equally across the new entrants at the review. Tax is then paid from that cash, as far as it
      goes; any rest stays due until the next review with exits (and is settled in full on the last day).
    high: daily high prices, needed only for the TradingView volatility measures (cfg.vol_freq "tv_month"/"tv_week").
    liquid: optional LiquidCfg: skim profit to a liquid fund on each +10% and refill on drawdowns (see LiquidCfg).
      Returns then cover the whole money (trading portfolio + liquid fund); the event log is td.attrs["liquid_log"]
      and the daily liquid balance td.attrs["liquid_balance"]."""
    if liquid and liquid.source not in ("pro_rata", "exit_cash"):
        raise ValueError(f"liquid.source must be pro_rata or exit_cash, got {liquid.source!r}")
    if liquid and liquid.dd_from not in ("last_skim", "peak"):
        raise ValueError(f"liquid.dd_from must be last_skim or peak, got {liquid.dd_from!r}")
    if reinvest not in REINVEST:
        raise ValueError(f"reinvest must be one of {REINVEST}, got {reinvest!r}")
    exits_only = reinvest == "exits_only"
    c = cfg.cost_bps / 1e4
    px_f, sig, adtv, vol = bt.signals(close, to, cfg, high, low)
    reb = set(reb_dates if reb_dates is not None else bt.review_dates(close.index, cfg))
    dates = close.index
    nxt = dict(zip(dates[:-1], dates[1:]))

    cash, shares, info = 1.0, {}, {}     # info[sym] = dict(entry_price, ranking_date, entry_rank, ...)
    trades, eq, turn_log = [], [], []
    started = False
    last_px = {}
    out_of_market = False                # True while the market filter has us in cash
    cash_daily = (1 + cfg.cash_rate) ** (1 / 252) - 1
    book = TaxBook(tax) if tax else None
    prev_fy = None
    top_w = []                           # largest single-stock weight at each close (concentration)
    interest = 0.0                       # cash interest earned while the market filter is off
    # liquid fund state: balance, unitised NAV of the trading portfolio, skim ladder level, peak, refill flags
    liq = 0.0
    liq_interest = 0.0
    liq_daily = (1 + (liquid.rate if liquid and liquid.rate is not None else cfg.cash_rate)) ** (1 / 252) - 1
    units, skim_level, peak_nav, refilled = 1.0, 1.0, 1.0, [False, False]
    book_nav = 1.0                       # NAV where profit was last booked (refill reference for dd_from="last_skim")

    def dd_ref():
        """Reference NAV for refill falls: where profit was last booked, or the peak (liquid.dd_from)."""
        return book_nav if liquid.dd_from == "last_skim" else peak_nav
    skim_due = 0.0                       # exit_cash mode: skim not yet paid for
    liq_log, liq_bal = [], []

    def sell_all(sym, price):
        """Sell the whole position at price; returns the gross value traded."""
        n = shares.pop(sym)
        if book:
            book.sell(sym, n, price * (1 - c), d)
        return n * price

    def close_trade(sym, d, price, reason, rank=None):
        """Record the exit of an open position and move it to the trade log."""
        t = info.pop(sym)
        t.update(exit_rank_date=d.date() if reason != "stop" else None, exit_rank=rank,
                 exit_reason=reason, sell_date=(d if reason == "stop" else nxt.get(d, d)).date(),
                 exit_price=price)
        trades.append(t)

    for d in dates:
        traded = 0.0
        if liquid and started:
            liq_interest += liq * liq_daily
            liq *= 1 + liq_daily
        if out_of_market:
            interest += cash * cash_daily
            cash *= 1 + cash_daily
        if book:                                           # financial year ended at the previous close
            fy = fy_of(d)
            if prev_fy and fy != prev_fy and started:
                book.close_year(prev_fy)
            prev_fy = fy
        row_c, row_o, row_l = px_f.loc[d], opn.loc[d], low.loc[d]
        # 1) intraday stop checks (positions bought at a previous close)
        if stop > 0:
            for sym in list(shares):
                lvl = info[sym]["entry_price"] * (1 - stop)
                o, l = row_o.get(sym), row_l.get(sym)
                if pd.isna(l) or pd.isna(o):
                    continue
                if l <= lvl:
                    fill = o if o <= lvl else lvl            # gap below the stop -> fill at open
                    val = sell_all(sym, fill)
                    cash += val * (1 - c)
                    traded += val
                    info[sym]["stop_fill"] = "gap at open" if o <= lvl else "at stop"
                    close_trade(sym, d, fill, "stop")
        # 2) mark to market at the close
        for sym in shares:
            if not pd.isna(row_c.get(sym)):
                last_px[sym] = row_c[sym]
        V = cash + sum(n * last_px[s] for s, n in shares.items())

        # 3) market filter at the close: below the EMA -> sell everything, sit in cash
        mkt_ok = True if market is None else bool(market.get(d, True))
        reentry = False
        if not mkt_ok:
            for sym in list(shares):
                val = sell_all(sym, last_px[sym])
                cash += val * (1 - c)
                traded += val
                close_trade(sym, d, last_px[sym], "market filter")
            V = cash
            if d in reb and not started:
                started = True               # common start date even if the first review is in cash
            out_of_market = started          # cash interest only counts once the backtest has started
        elif out_of_market:
            out_of_market, reentry = False, True

        # tax for a finished financial year: paid at the next review, or at once if in cash
        # (exits_only: from exit cash, inside the review below, unless the whole portfolio is in cash)
        if book and book.pending and (not shares or (not exits_only and (d in reb or reentry))):
            cash -= book.pay()
            V = cash + sum(n * last_px[x] for x, n in shares.items())

        # 4) review at the close (scheduled, or re-entry after the market filter turns back on)
        if mkt_ok and (d in reb or (reentry and started)):
            s = bt.ranked_eligible(d, sig, adtv, close, vol, cfg)
            if len(s) >= cfg.buffer:
                started = True
                rank = {k: i + 1 for i, k in enumerate(s.index)}
                new = bt.select_holdings(set(shares), list(s.index), cfg.top_n, cfg.buffer)
                for sym in list(shares):                       # sells
                    if sym not in new:
                        val = sell_all(sym, last_px[sym])
                        cash += val * (1 - c)
                        traded += val
                        r = rank.get(sym)
                        why = ("rank > %d" % cfg.buffer if r else
                               bt.ineligible_reason(d, sym, sig, adtv, close, vol, cfg))
                        close_trade(sym, d, last_px[sym], why, r)
                # liquid fund decision at a scheduled review, on the NAV after this review's exits
                skim_now, refill_now = 0.0, 0.0
                if liquid and d in reb:
                    V_now = cash + sum(n * last_px[x] for x, n in shares.items())
                    nav = V_now / units
                    if nav > peak_nav:
                        peak_nav = nav
                        if liquid.dd_from == "peak":
                            refilled = [False, False]                     # new peak: refills re-arm
                    if liquid.skim_from_low and nav < skim_level:
                        skim_level = nav                                  # ladder restarts from the lowest point
                    if nav >= skim_level * (1 + liquid.skim_step):
                        amt = liquid.skim_frac * units * (nav - skim_level)   # 10% of the profit since the last level
                        liq_log.append(dict(date=d.date(), event="skim due", amount=amt, nav=nav,
                                            drawdown_pct=(nav / dd_ref() - 1) * 100,
                                            note=f"NAV +{(nav / skim_level - 1) * 100:.1f}% since level "
                                                 f"{skim_level:.4f}"))
                        skim_level = nav
                        skim_due += amt
                        book_nav = nav                                    # profit booked here: new refill reference
                        if liquid.dd_from == "last_skim":
                            refilled = [False, False]
                    dd = nav / dd_ref() - 1
                    if dd <= -liquid.dd_step and not refilled[0] and liq > 0:
                        refill_now += liquid.refill1 * liq
                        refilled[0] = True
                    if dd <= -2 * liquid.dd_step and not refilled[1] and liq - refill_now > 0:
                        refill_now += liquid.refill2 * (liq - refill_now)
                        refilled[1] = refilled[0] = True
                    if liquid.source == "exit_cash" and skim_due > 0:   # pay from exit cash before buying entrants
                        take = min(skim_due, max(cash, 0.0))
                        if take > 0:
                            units -= take / ((cash + sum(n * last_px[x] for x, n in shares.items())) / units)
                            cash -= take
                            liq += take
                            skim_due -= take
                            liq_log.append(dict(date=d.date(), event="skim paid (exit cash)", amount=take, nav=nav,
                                                drawdown_pct=dd * 100, note=f"still due {skim_due:.6f}"))
                    elif liquid.source == "pro_rata":
                        skim_now, skim_due = skim_due, 0.0
                if exits_only:
                    if book and book.pending:                  # tax from exit / idle cash, as far as it goes
                        cash -= book.pay(cap=cash)
                    entrants = [x for x in new if x not in shares]
                    alloc = cash / len(entrants) if entrants and cash > 0 else 0.0
                    V_entry = cash + sum(n * last_px[x] for x, n in shares.items())   # portfolio value at the review
                    for sym in entrants:                       # buy only the new entrants, equal split of cash
                        p = row_c[sym]
                        n = alloc / (p * (1 + c))
                        traded += n * p
                        cash -= alloc
                        shares[sym] = n
                        last_px[sym] = p
                        if book:
                            book.buy(sym, n, p * (1 + c), d)
                        info[sym] = dict(symbol=sym, ranking_date=d.date(), buy_date=nxt.get(d, d).date(),
                                         entry_rank=rank[sym], entry_3m_return_pct=round(s[sym] * 100, 2),
                                         entry_price=p, stop_price=p * (1 - stop) if stop > 0 else None,
                                         shares=n, invested=alloc, portfolio_value_at_entry=V_entry,
                                         entry_vol=None if vol is None else vol.loc[d, sym])
                    new = []                                   # skip the equal-weight reset below
                V = cash + sum(n * last_px[x] for x, n in shares.items())
                tgt = V / len(new) if new else 0.0
                for sym in new:                                # buys + resize to equal weight
                    p = row_c[sym]
                    cur = shares.get(sym, 0.0) * p
                    diff = tgt - cur
                    traded += abs(diff)
                    cash -= diff + abs(diff) * c
                    if book:                                   # top-up = new lot, trim = FIFO sale
                        if diff > 0:
                            book.buy(sym, diff / p, p * (1 + c), d)
                        elif diff < 0:
                            book.sell(sym, -diff / p, p * (1 - c), d)
                    shares[sym] = tgt / p
                    last_px[sym] = p
                    if sym not in info:                        # (equal_weight: shares change at later reviews)
                        info[sym] = dict(symbol=sym, ranking_date=d.date(), buy_date=nxt.get(d, d).date(),
                                         entry_rank=rank[sym], entry_3m_return_pct=round(s[sym] * 100, 2),
                                         entry_price=p, stop_price=p * (1 - stop) if stop > 0 else None,
                                         shares=tgt / p, invested=tgt * (1 + c), portfolio_value_at_entry=V,
                                         entry_vol=None if vol is None else vol.loc[d, sym])
                V = cash + sum(n * last_px[x] for x, n in shares.items())
                # liquid fund moves after the buys: pro-rata skim, then refill split equally across holdings
                if skim_now > 0 and V > 0:
                    nav = V / units
                    H = sum(n * last_px[x] for x, n in shares.items())
                    from_cash = min(max(cash, 0.0), skim_now)
                    cash -= from_cash
                    need = skim_now - from_cash
                    f = min(need / ((1 - c) * H), 1.0) if H > 0 else 0.0
                    for sym in list(shares):
                        n_sell = shares[sym] * f
                        val = n_sell * last_px[sym]
                        if book:
                            book.sell(sym, n_sell, last_px[sym] * (1 - c), d)
                        shares[sym] -= n_sell
                        traded += val
                        cash += val * (1 - c)
                    moved = from_cash + min(need, f * H * (1 - c))
                    cash -= moved - from_cash
                    units -= moved / nav
                    liq += moved
                    liq_log.append(dict(date=d.date(), event="skim paid (sold same % of every holding)",
                                        amount=moved, nav=nav, drawdown_pct=(nav / dd_ref() - 1) * 100,
                                        note=f"sold {f * 100:.2f}% of each holding"))
                if refill_now > 0 and shares:
                    nav = V / units
                    per = refill_now / len(shares)
                    for sym in list(shares):
                        p = last_px[sym]
                        n_buy = per / (p * (1 + c))
                        shares[sym] += n_buy
                        traded += n_buy * p
                        if book:
                            book.buy(sym, n_buy, p * (1 + c), d)
                    liq -= refill_now
                    units += refill_now / nav
                    liq_log.append(dict(date=d.date(), event="refill (split equally across holdings)",
                                        amount=refill_now, nav=nav, drawdown_pct=(nav / dd_ref() - 1) * 100,
                                        note=f"{len(shares)} holdings, {per:.6f} each"))
                elif refill_now > 0:                           # no holdings: undo the flags, try next review
                    refilled = [False, False]
                V = cash + sum(n * last_px[x] for x, n in shares.items())
        if book and d == dates[-1] and started:            # tax on gains realised so far
            book.close_year(fy_of(d) + " (to date)")
            cash -= book.pay()
            V = cash + sum(n * last_px[x] for x, n in shares.items())
        if started:
            eq.append((d, V + liq))                          # whole money: trading portfolio + liquid fund
            turn_log.append((d, traded / (V + liq) if V + liq else 0.0))
            if liquid:
                liq_bal.append((d, liq))
            if shares and V > 0:
                top_w.append(max(n * last_px[x] for x, n in shares.items()) / V)

    last = dates[-1]
    for sym in list(info):
        t = info.pop(sym)
        t.update(exit_rank_date=None, exit_rank=None, exit_reason="OPEN (marked at %s)" % last.date(),
                 sell_date=None, exit_price=last_px[sym])
        trades.append(t)

    eq = pd.Series(dict(eq)).sort_index()
    ret = eq.pct_change().fillna(eq.iloc[0] - 1)
    turn = pd.Series(dict(turn_log)).sort_index()
    td = bt.add_trade_pnl(pd.DataFrame(trades), cfg.cost_bps, last)
    if "stop_fill" not in td:
        td["stop_fill"] = None
    td["exit_rank"] = td["exit_rank"].astype("Int64")
    for col in ("entry_price", "exit_price", "stop_price"):
        td[col] = pd.to_numeric(td[col]).round(2)
    cols = ["symbol", "ranking_date", "entry_rank", "entry_3m_return_pct", "buy_date", "entry_price",
            "stop_price", "exit_rank_date", "exit_rank", "exit_reason", "stop_fill", "sell_date",
            "exit_price", "holding_days", "gross_pnl_pct", "net_pnl_pct"]
    extra = [k for k in ("shares", "invested", "portfolio_value_at_entry", "entry_vol") if k in td]   # for trade_report
    td = td[cols + extra].sort_values(["buy_date", "entry_rank"]).reset_index(drop=True)
    td.attrs["max_weight"] = max(top_w) if top_w else 0.0           # worst-case concentration
    td.attrs["cash_interest"] = interest
    if liquid:
        td.attrs["liquid_log"] = pd.DataFrame(liq_log, columns=["date", "event", "amount", "nav", "drawdown_pct", "note"])
        td.attrs["liquid_balance"] = pd.Series(dict(liq_bal)).sort_index()
        td.attrs["liquid_interest"] = liq_interest
        td.attrs["liquid_end"] = liq
    td.attrs["avg_max_weight"] = sum(top_w) / len(top_w) if top_w else 0.0
    if book:
        td.attrs["tax_log"] = book.log_df(tax.capital_inr)
        td.attrs["tax_paid"] = book.paid
    return ret, turn, td


def stop_impact(td: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Compare every stopped trade with the same trade (symbol, buy_date) in the no-stop run."""
    st = td[td["exit_reason"] == "stop"]
    m = st.merge(base[["symbol", "buy_date", "net_pnl_pct"]], on=["symbol", "buy_date"],
                 suffixes=("", "_nostop"))
    saved = int((m["net_pnl_pct_nostop"] < m["net_pnl_pct"]).sum())
    reentered = sum(((td["symbol"] == r.symbol) & (td["buy_date"] > r.sell_date)).any()
                    for r in st.itertuples())
    return {"stops_saved_money": saved, "stops_cost_money": len(m) - saved,
            "avg_stopped_trade_%": round(m["net_pnl_pct"].mean(), 1) if len(m) else None,
            "same_trades_without_stop_%": round(m["net_pnl_pct_nostop"].mean(), 1) if len(m) else None,
            "stopped_then_rebought": int(reentered)}


def main():
    """CLI: run the backtest for each stop level and print/save the comparison."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(paths.DB))
    ap.add_argument("--cost-bps", type=float, default=12.0)
    ap.add_argument("--stops", type=float, nargs="+", default=[0.0, 0.20, 0.25])
    ap.add_argument("--max-vol-pctile", type=float, default=1.0, help="volatility filter, 1.0 = off")
    ap.add_argument("--vol-window", type=int, default=63, help="trading days for volatility")
    ap.add_argument("--vol-freq", choices=["daily", "weekly"], default="daily", help="returns used for volatility")
    ap.add_argument("--out", default=str(paths.RESULTS_DIR / "stoploss"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = bt.Cfg(cost_bps=a.cost_bps, max_vol_pctile=a.max_vol_pctile,
                 vol_window=a.vol_window, vol_freq=a.vol_freq)
    close, opn, low, to = load(a.db)
    rows, daily = [], {}
    base = None
    if any(st > 0 for st in a.stops):            # no-stop trades, to judge each stop exit
        base = simulate(close, opn, low, to, cfg, 0.0)[2]
    for st in a.stops:
        name = "no_stop" if st == 0 else f"stop_{int(round(st * 100))}"
        ret, turn, td = simulate(close, opn, low, to, cfg, st)
        td.to_csv(out / f"trades_{name}.csv", index=False)
        daily[name] = ret
        closed = td[td["sell_date"].notna()]
        yrs = len(ret) / 252
        rows.append({
            "variant": name, **bt.stats_row(ret),
            "trades": len(td), "stop_exits": int((td["exit_reason"] == "stop").sum()),
            "stop_gap_fills": int((td["stop_fill"] == "gap at open").sum()),
            "win_rate_%": round((closed.net_pnl_pct > 0).mean() * 100, 1),
            "avg_win_%": round(closed[closed.net_pnl_pct > 0].net_pnl_pct.mean(), 2),
            "avg_loss_%": round(closed[closed.net_pnl_pct <= 0].net_pnl_pct.mean(), 2),
            "worst_trade_%": round(closed.net_pnl_pct.min(), 2),
            "annual_turnover_x": round(turn.sum() / yrs, 2),
            "start": str(ret.index[0].date()), "end": str(ret.index[-1].date()),
            **(stop_impact(td, base) if st > 0 else {}),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "daily_returns.csv")
    eqy = (1 + pd.DataFrame(daily)).cumprod()
    eqy.groupby(eqy.index.year).last().round(2).to_csv(out / "year_end_value_per_1cr.csv")
    print(summ.T.to_string(header=False))
    print("\nYear-end value of Rs 1 cr:\n", eqy.groupby(eqy.index.year).last().round(2).to_string())


if __name__ == "__main__":
    main()
