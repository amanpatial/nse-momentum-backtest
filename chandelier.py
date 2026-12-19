"""Chandelier Exit on weekly bars, as the exit rule for the share-based engine (stoploss_backtest.simulate).

Weekly bars are built from the adjusted daily data: week high = max high, week low = min low, week close = last close,
dated on the last trading day of the week. Same formula as TradingView's "Chandelier Exit" script:
  ATR        = Wilder ATR of the weekly bars over `period` weeks (RMA of the true range)
  long line  = highest(close, period) - mult x ATR        (highest HIGH instead when use_close is False)
  ratchet    : while the previous weekly close was above the previous line, the line never moves down
  exit       : a weekly close below the previous week's line (TradingView's "sell" signal)
The final week counts only once it is complete (its last trading day is a Friday or the data runs past it),
so a mid-week data end never triggers an exit on a partial week.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChandelierCfg:
    """Weekly Chandelier Exit: holdings are sold only on its signal (not on rank); entries still at reviews."""
    period: int = 22          # weeks for the ATR and the highest close / high
    mult: float = 3.0         # ATR multiple below the highest close / high
    use_close: bool = True    # True: highest CLOSE (TradingView default); False: highest HIGH
    rank_exit: bool = False   # False: the Chandelier line is the only exit (rank ignored); True: ALSO sell at reviews
                              # by the usual rank / eligibility rule (whichever comes first)


def weekly_bars(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame):
    """Weekly high, low and close tables, indexed by each week's last trading day in the data."""
    key = close.index.to_period("W-FRI")
    last_day = close.index.to_series().groupby(key).max()
    wk = lambda df, how: getattr(df.groupby(key), how)().set_axis(last_day.values, axis=0)
    wh, wl, wc = wk(high.reindex_like(close), "max"), wk(low.reindex_like(close), "min"), wk(close, "last")
    if last_day.iloc[-1].weekday() < 4:              # last week not finished yet: no weekly close
        wh, wl, wc = wh.iloc[:-1], wl.iloc[:-1], wc.iloc[:-1]
    return wh, wl, wc


def chandelier(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, cfg: ChandelierCfg):
    """Weekly Chandelier long line and exit signal per stock.
    Returns (line, exit): date x symbol tables on weekly-close dates. exit[t] is True when the week-t close is below
    the line of week t-1; line is the ratcheted line at each week (NaN until `period` weeks of data)."""
    wh, wl, wc = weekly_bars(close, high, low)
    prev_c = wc.shift(1)
    tr = pd.concat([wh - wl, (wh - prev_c).abs(), (wl - prev_c).abs()]).groupby(level=0).max().reindex(wc.index)
    tr = tr.where(wh.notna() & wl.notna())
    atr = tr.ewm(alpha=1 / cfg.period, adjust=False, min_periods=cfg.period).mean()   # Wilder's RMA
    top = (wc if cfg.use_close else wh).rolling(cfg.period, min_periods=cfg.period).max()
    raw = (top - cfg.mult * atr).to_numpy()
    c = wc.to_numpy()
    line = np.full_like(raw, np.nan)
    ex = np.zeros_like(raw, dtype=bool)
    for t in range(raw.shape[0]):
        if t == 0:
            line[t] = raw[t]
            continue
        prev = line[t - 1]
        keep_up = c[t - 1] > prev                     # NaN compares False
        line[t] = np.where(keep_up, np.fmax(raw[t], prev), raw[t])
        ex[t] = c[t] < prev
    return (pd.DataFrame(line, index=wc.index, columns=wc.columns),
            pd.DataFrame(ex, index=wc.index, columns=wc.columns))
