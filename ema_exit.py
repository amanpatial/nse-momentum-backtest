"""Daily EMA exit for the share-based engine (stoploss_backtest.simulate): sell a holding when it closes below its
own exponential moving average of daily closes.

  EMA   = exponential moving average of the adjusted daily close over `span` days (alpha = 2 / (span + 1), as
          TradingView's ema(); needs `span` closes before it exists)
  exit  : the day's close is below that day's EMA. The holding is sold at that close; the cash waits for the next
          review (month-end by default), which fills empty slots with the best-ranked stocks not held, skipping any
          that closed below their EMA on the review day or have too little history for the EMA (ema_entry_block).
          Rank is otherwise ignored: a holding is kept for as long as it closes at or above its EMA (unless
          rank_exit is set).
  refill: with refill=True the empty slots are filled at the next day's close instead (same choice of stocks), with
          the idle cash split equally across them; other holdings are not touched until the next review.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EmaExitCfg:
    """Daily close below the stock's EMA: the only exit (entries still at reviews, by rank)."""
    span: int = 10            # EMA length in trading days (10, 15, ...)
    rank_exit: bool = False   # True: ALSO sell at reviews by the usual rank / eligibility rule (whichever comes first)
    refill: bool = False      # True: fill empty slots at the NEXT day's close instead of waiting for the next review


def ema_exit(close: pd.DataFrame, cfg: EmaExitCfg):
    """(ema, exit): the daily EMA of each stock's close and the exit signal (close < EMA), both date x symbol.
    Days without a close keep the EMA unchanged and give no signal."""
    ema = close.ffill().ewm(span=cfg.span, adjust=False, min_periods=cfg.span).mean().where(close.notna())
    exit_ = (close < ema).fillna(False)
    return ema, exit_


def ema_entry_block(close: pd.DataFrame, ema: pd.DataFrame) -> pd.DataFrame:
    """True where a stock may NOT be bought: its latest close is below its EMA, or it has too little history for the
    EMA to exist yet (an entry needs the close at or above a real EMA, e.g. 200 days of prices for EMA 200)."""
    return ~(close.ffill() >= ema.ffill())
