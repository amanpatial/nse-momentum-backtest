"""Nifty 50 protective put hedge for the share-based engine (stoploss_backtest.simulate).

RULES
  * At each quarterly Nifty expiry (last Thursday of Mar / Jun / Sep / Dec; last Tuesday from Sep 2025; the trading
    day before if that is a holiday), the expiring put is settled at its intrinsic value and a new put expiring at the
    next quarterly expiry is bought at the close. The first put is bought on the first invested close of the backtest
    (expiring at the next quarterly expiry at least min_days away).
  * Strike = Nifty close x (1 - otm), i.e. 5% out of the money by default.
  * Size: hedge the value invested in stocks, but spend at most `budget` (0.5%) of the portfolio value on the premium.
    If the full cover would cost more, buy less: cover = min(invested, budget x portfolio / premium per Re 1 hedged).
  * No historical option prices are available, so the premium is a Black-Scholes price with implied volatility =
    India VIX + skew (OTM puts trade above ATM volatility). Before VIX data (Mar 2008) the Nifty's realised 63-day
    volatility + skew is used instead. Option trading costs, STT and tax on option gains are ignored.
  * The premium is paid from the portfolio (cash first, then the same % of every holding is sold) and any expiry payout
    goes back to portfolio cash, invested at the next review. The put is valued daily (Black-Scholes) in the equity
    curve. While the market filter has the portfolio in cash nothing new is bought (a live put is held to expiry).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TUESDAY_EXPIRY_FROM = pd.Timestamp("2025-09-01")   # NSE moved Nifty expiries from Thursday to Tuesday


@dataclass(frozen=True)
class HedgeCfg:
    """Quarterly Nifty 50 put hedge settings (see module docstring)."""
    budget: float = 0.005      # max premium per quarter, share of portfolio value
    otm: float = 0.05          # strike this far below the Nifty close
    skew: float = 0.02         # added to India VIX / realised vol (0.02 = 2 vol points)
    rate: float = 0.065        # risk-free rate for Black-Scholes
    div_yield: float = 0.012   # Nifty dividend yield for Black-Scholes
    min_days: int = 20         # first put only: skip an expiry closer than this many calendar days


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_put(S: float, K: float, T: float, sigma: float, r: float, q: float) -> float:
    """Black-Scholes European put price (T in years). At or after expiry: intrinsic value."""
    if T <= 0 or sigma <= 0:
        return max(K - S, 0.0)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    return K * math.exp(-r * T) * _ncdf(-d2) - S * math.exp(-q * T) * _ncdf(-d1)


def quarterly_expiries(dates: pd.DatetimeIndex) -> list:
    """Quarterly Nifty expiries that fall within dates: last Thursday (last Tuesday from Sep 2025) of Mar/Jun/Sep/Dec,
    moved to the previous trading day in dates if that day is a holiday."""
    out = []
    for y in range(dates[0].year, dates[-1].year + 1):
        for m in (3, 6, 9, 12):
            month_end = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
            wd = 1 if month_end >= TUESDAY_EXPIRY_FROM else 3
            day = month_end - pd.Timedelta(days=(month_end.weekday() - wd) % 7)
            tr = dates[(dates <= day) & (dates.month == m) & (dates.year == y)]
            if len(tr) and day >= dates[0]:
                out.append(tr[-1])
    return out


class PutHedge:
    """State of the rolling put: valuation, settlement at expiry and quarterly purchase, with an event log."""

    def __init__(self, cfg: HedgeCfg, index_close: pd.Series, vix: pd.Series | None, dates: pd.DatetimeIndex):
        self.cfg = cfg
        self.S = index_close.reindex(dates.union(index_close.index)).ffill(limit=5).reindex(dates)
        rv = index_close.pct_change().rolling(63, min_periods=50).std() * np.sqrt(252)
        self.rv = rv.reindex(dates.union(rv.index)).ffill(limit=5).reindex(dates)
        self.vix = (vix.reindex(dates.union(vix.index)).ffill(limit=5).reindex(dates) / 100) if vix is not None else None
        self.expiries = quarterly_expiries(dates)
        self.expiry_set = set(self.expiries)
        self.units = 0.0           # index units (notional = units x Nifty)
        self.K = self.expiry = None
        self.bought_any = False
        self.premium_paid = self.payout = self.last_value = 0.0
        self.log = []

    def iv(self, d):
        """Implied volatility for date d and its source, or (nan, None) if no data."""
        if self.vix is not None and not pd.isna(self.vix.get(d)):
            return self.vix[d] + self.cfg.skew, "India VIX"
        if not pd.isna(self.rv.get(d)):
            return self.rv[d] + self.cfg.skew, "realised 63d"
        return float("nan"), None

    def value(self, d) -> float:
        """Market value of the live put at the close of d (0 if none)."""
        if not self.units:
            return 0.0
        S = self.S.get(d)
        if pd.isna(S):
            return self.last_value
        sigma, _ = self.iv(d)
        T = (self.expiry - d).days / 365
        self.last_value = self.units * bs_put(S, self.K, T, sigma if not pd.isna(sigma) else 0.0,
                                              self.cfg.rate, self.cfg.div_yield)
        return self.last_value

    def settle(self, d) -> float:
        """At or after the live put's expiry: pay out its intrinsic value and close it. Returns the payout."""
        if not self.units or d < self.expiry:
            return 0.0
        S = self.S.get(d)
        pay = self.units * max(self.K - S, 0.0) if not pd.isna(S) else 0.0
        self.payout += pay
        self.log.append(dict(date=d.date(), event="expiry", nifty=S, strike=self.K, iv_pct=None, iv_source=None,
                             put_pct_of_nifty=None, cover_pct=None, premium_pct=None,
                             payout_pct=None, cash_flow=pay, expiry=self.expiry.date()))
        self.units, self.K, self.expiry = 0.0, None, None
        return pay

    def due(self, d) -> bool:
        """True if a new put should be bought at the close of d (no live put, and d is an expiry or the first one)."""
        return not self.units and (d in self.expiry_set or not self.bought_any)

    def buy(self, d, V: float, invested: float) -> float:
        """Buy the put for the next quarterly expiry, hedging up to `invested` with a premium of at most
        budget x V. Returns the premium to pay (0 if nothing bought)."""
        S = self.S.get(d)
        sigma, src = self.iv(d)
        min_days = 1 if self.bought_any else self.cfg.min_days
        later = [e for e in self.expiries if (e - d).days >= min_days]
        if pd.isna(S) or pd.isna(sigma) or not later or invested <= 0 or V <= 0:
            return 0.0
        expiry = later[0]
        K = S * (1 - self.cfg.otm)
        p = bs_put(S, K, (expiry - d).days / 365, sigma, self.cfg.rate, self.cfg.div_yield)
        frac = p / S                                         # premium per Re 1 of notional hedged
        cover = min(invested, self.cfg.budget * V / frac) if frac > 0 else invested
        self.units, self.K, self.expiry, self.bought_any = cover / S, K, expiry, True
        prem = self.units * p
        self.last_value = prem
        self.premium_paid += prem
        self.log.append(dict(date=d.date(), event="buy", nifty=S, strike=K, iv_pct=sigma * 100, iv_source=src,
                             put_pct_of_nifty=frac * 100, cover_pct=cover / invested * 100, premium_pct=prem / V * 100,
                             payout_pct=None, cash_flow=-prem, expiry=expiry.date()))
        return prem

    def log_df(self) -> pd.DataFrame:
        """Event log; payout_pct on expiry rows = payout as % of that quarter's premium."""
        df = pd.DataFrame(self.log)
        if len(df):
            prem = df["cash_flow"].where(df["event"] == "buy").ffill().abs()
            df.loc[df["event"] == "expiry", "payout_pct"] = df["cash_flow"] / prem * 100
        return df


# ---------------------------------------------------------------- simple quarter-by-quarter check (dashboard "Hedge check")

def quarterly_check(nifty: pd.Series, vix: pd.Series | None, port_ret: pd.Series, otm: float = 0.05,
                    cover: float = 1.0, skew: float = 0.02, rate: float = 0.065, div_yield: float = 0.012) -> pd.DataFrame:
    """Calendar quarters (first to last trading day, e.g. 1 Jan to 31 Mar): a put struck otm below the Nifty close on
    the first day, covering `cover` x the portfolio value that day, settled at the Nifty close on the last day.

    payout = cover x max(Nifty fall - otm, 0) of the portfolio value; premium = cover x Black-Scholes put price per
    Re 1 (India VIX + skew on the first day; realised 63-day volatility + skew before VIX data). Returns one row per
    complete quarter of port_ret (daily portfolio returns), with the portfolio value (no hedge, start = 1) and the
    hedged value, where each quarter's hedge result (payout - premium) is added to the portfolio and compounds.
    Ignores option costs, tax, and the small effect of paying the premium out of the invested money."""
    days = port_ret.index
    S = nifty.reindex(days.union(nifty.index)).ffill(limit=5).reindex(days)
    rv = nifty.pct_change().rolling(63, min_periods=50).std() * np.sqrt(252)
    rv = rv.reindex(days.union(rv.index)).ffill(limit=5).reindex(days)
    vx = vix.reindex(days.union(vix.index)).ffill(limit=5).reindex(days) / 100 if vix is not None else None
    growth = (1 + port_ret.fillna(0.0)).cumprod()
    rows, plain, hedged = [], 1.0, 1.0
    for q, idx in pd.Series(days, index=days).groupby(days.to_period("Q")):
        d0, d1 = idx.iloc[0], idx.iloc[-1]
        if (d0 - q.start_time).days > 7 or (q.end_time - d1).days > 7:
            continue                                         # part quarter at either end of the data
        s0, s1 = S[d0], S[d1]
        sig = vx[d0] if vx is not None and not pd.isna(vx[d0]) else rv[d0]
        if pd.isna(s0) or pd.isna(s1) or pd.isna(sig):
            continue
        sig += skew
        prem = bs_put(s0, s0 * (1 - otm), (d1 - d0).days / 365, sig, rate, div_yield) / s0   # per Re 1 hedged
        fall = (s0 - s1) / s0
        pay = max(fall - otm, 0.0)
        r_q = growth[d1] / growth[d0] - 1                    # portfolio return over the quarter (first close to last)
        v0p, v0h = plain, hedged
        plain *= 1 + r_q
        hedged *= 1 + r_q + cover * (pay - prem)
        rows.append(dict(quarter=str(q), start=d0.date(), end=d1.date(), nifty_start=s0, nifty_end=s1,
                         nifty_pts=s1 - s0, nifty_pct=-fall * 100, strike=s0 * (1 - otm), beyond_strike_pct=pay * 100,
                         iv_pct=sig * 100, put_cost_pct=prem * 100, portfolio_pct=r_q * 100,
                         value_start=v0h, payout=v0h * cover * pay, premium=v0h * cover * prem,
                         net=v0h * cover * (pay - prem), value_no_hedge=plain, value_hedged=hedged))
    return pd.DataFrame(rows)


def check_summary(q: pd.DataFrame) -> dict:
    """Headline numbers of a quarterly_check table (amounts per Rs 1 of starting capital)."""
    if q.empty:
        return {}
    years = (pd.Timestamp(q["end"].iloc[-1]) - pd.Timestamp(q["start"].iloc[0])).days / 365.25
    plain = pd.concat([pd.Series([1.0]), q["value_no_hedge"]]).reset_index(drop=True)
    hedged = pd.concat([pd.Series([1.0]), q["value_hedged"]]).reset_index(drop=True)
    dd = lambda v: (v / v.cummax() - 1).min()                # noqa: E731 (drawdown on quarter-end values)
    return dict(quarters=len(q), paid_out=int((q["payout"] > 0).sum()), payout=q["payout"].sum(),
                premium=q["premium"].sum(), net=q["net"].sum(),
                cagr_no_hedge=plain.iloc[-1] ** (1 / years) - 1, cagr_hedged=hedged.iloc[-1] ** (1 / years) - 1,
                final_no_hedge=plain.iloc[-1], final_hedged=hedged.iloc[-1],
                worst_q_no_hedge=q["portfolio_pct"].min(),
                worst_q_hedged=((q["value_hedged"] / q["value_start"] - 1) * 100).min(),
                dd_no_hedge=dd(plain), dd_hedged=dd(hedged))
