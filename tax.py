"""Indian capital gains tax on listed equity, for the share-based engine (stoploss_backtest.simulate).

Rules modelled (equity shares, STT paid, rates from 23 Jul 2024; change TaxCfg if they change):
  * Short-term (held 12 months or less): STCG at stcg_rate (20%).
  * Long-term (held more than 12 months): LTCG at ltcg_rate (12.5%) on gains above ltcg_exemption_inr
    (Rs 1.25 lakh) per financial year.
  * Health & education cess (4%) on the tax. Surcharge (income-dependent) is not modelled.
  * Lots: every buy (including top-ups when a holding is reset to equal weight) is a tax lot with its own
    date and cost; every sell (full exit, stop, market-filter exit, or partial trim at a review) is matched
    first-in-first-out. Cost basis includes the buy-side cost; proceeds are net of the sell-side cost.
  * Set-off within a financial year (April-March): short-term losses offset short-term then long-term gains;
    long-term losses offset only long-term gains. Unused losses are carried forward (8-year limit not applied)
    and set off the same way in later years.
  * The tax for a financial year is paid from the portfolio at the first review on/after 1 April (or at once
    if the portfolio is in cash), so less capital is reinvested. On the last day of the backtest the tax on
    gains realised so far is deducted too. Unrealised gains on open positions are not taxed.
Amounts are in portfolio units (starting capital = 1.0); capital_inr converts the rupee exemption.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TaxCfg:
    """Tax settings (defaults: Indian listed equity, individual, FY 2024-25 onwards)."""
    stcg_rate: float = 0.20
    ltcg_rate: float = 0.125
    cess: float = 0.04
    ltcg_exemption_inr: float = 125_000.0
    capital_inr: float = 1e7          # starting capital (Rs 1 crore); scales the rupee exemption
    long_term_days: int = 365         # held more than this many days = long-term


# Foreign-listed ETFs (e.g. US-listed country ETFs bought under LRS), bought from 1 Apr 2023 onwards / sold from
# 23 Jul 2024: short-term (held 24 months or less) is taxed at the slab rate, long-term at 12.5% without
# indexation, and there is no Rs 1.25 lakh exemption (that is only for STT-paid Indian equity, section 112A).
def foreign_etf(slab_rate: float = 0.30, ltcg_rate: float = 0.125, cess: float = 0.04,
                capital_inr: float = 1e7) -> TaxCfg:
    """TaxCfg for foreign ETFs held by an Indian resident (slab-rate STCG, 24-month long-term threshold)."""
    return TaxCfg(stcg_rate=slab_rate, ltcg_rate=ltcg_rate, cess=cess, ltcg_exemption_inr=0.0,
                  capital_inr=capital_inr, long_term_days=730)


def fy_of(d: pd.Timestamp) -> str:
    """Indian financial year label of a date, e.g. 2015-06-30 -> 'FY2015-16'."""
    y = d.year if d.month >= 4 else d.year - 1
    return f"FY{y}-{str(y + 1)[-2:]}"


class TaxBook:
    """Tax lots, realised gains per financial year, loss carry-forward and the tax bill."""

    def __init__(self, cfg: TaxCfg, fx: pd.Series | None = None):
        """fx: optional rupees per unit of the price currency by date (1.0 at the start); lots, gains and tax are
        then kept in rupees, and pay() converts the tax back to the price currency at that day's rate."""
        self.cfg = cfg
        self.fx = fx
        self.lots: dict[str, deque] = {}
        self.st = self.lt = 0.0            # realised gains in the current financial year
        self.cf_st = self.cf_lt = 0.0      # losses carried forward
        self.pending = 0.0                 # tax due, not yet paid
        self.paid = 0.0
        self.log: list[dict] = []

    def buy(self, sym: str, n: float, unit_cost: float, d) -> None:
        """Add a lot of n shares at unit_cost (price incl. buy cost) bought on d."""
        if self.fx is not None:
            unit_cost *= self.fx.at[pd.Timestamp(d)]
        if n > 0:
            self.lots.setdefault(sym, deque()).append([n, unit_cost, pd.Timestamp(d)])

    def sell(self, sym: str, n: float, unit_proceeds: float, d) -> None:
        """Sell n shares at unit_proceeds (price net of sell cost) on d, FIFO; book short/long-term gains."""
        q = self.lots.get(sym)
        d = pd.Timestamp(d)
        if self.fx is not None:
            unit_proceeds *= self.fx.at[d]
        while n > 1e-12 and q:
            lot = q[0]
            take = min(n, lot[0])
            gain = take * (unit_proceeds - lot[1])
            if (d - lot[2]).days > self.cfg.long_term_days:
                self.lt += gain
            else:
                self.st += gain
            lot[0] -= take
            n -= take
            if lot[0] <= 1e-12:
                q.popleft()
        if q is not None and not q:
            del self.lots[sym]

    def close_year(self, fy: str) -> float:
        """End of a financial year: set off losses, compute the tax, add it to pending; returns the tax."""
        c = self.cfg
        st, lt = self.st, self.lt
        st_loss, lt_loss = max(-st, 0.0), max(-lt, 0.0)
        st, lt = max(st, 0.0), max(lt, 0.0)
        u = min(st_loss, lt); lt -= u; st_loss -= u                 # this year's ST loss vs LT gain
        u = min(self.cf_lt, lt); lt -= u; self.cf_lt -= u           # brought-forward LT loss vs LT gain
        u = min(self.cf_st, st); st -= u; self.cf_st -= u           # brought-forward ST loss vs ST gain ...
        u = min(self.cf_st, lt); lt -= u; self.cf_st -= u           # ... then vs LT gain
        self.cf_st += st_loss
        self.cf_lt += lt_loss
        exempt = c.ltcg_exemption_inr / c.capital_inr
        lt_taxable = max(lt - exempt, 0.0)
        tax = (st * c.stcg_rate + lt_taxable * c.ltcg_rate) * (1 + c.cess)
        self.log.append({"fy": fy, "st_gain": self.st, "lt_gain": self.lt, "st_taxable": st,
                         "lt_taxable": lt_taxable, "tax": tax, "loss_cf_st": self.cf_st, "loss_cf_lt": self.cf_lt})
        self.st = self.lt = 0.0
        self.pending += tax
        return tax

    def pay(self, cap: float | None = None, d=None) -> float:
        """Return the tax to deduct from cash now: all that is pending, or at most cap (the rest stays pending).
        With fx, the tax is in rupees and cap / the result are in the price currency, converted at date d."""
        rate = self.fx.at[pd.Timestamp(d)] if self.fx is not None else 1.0
        x = self.pending if cap is None else min(self.pending, max(cap, 0.0) * rate)
        self.pending -= x
        self.paid += x
        return x / rate

    def log_df(self, capital_inr: float | None = None) -> pd.DataFrame:
        """Per-year log; amounts in Rs crore when capital_inr is given, else in portfolio units."""
        df = pd.DataFrame(self.log)
        if capital_inr and len(df):
            num = [c for c in df.columns if c != "fy"]
            df[num] = df[num] * capital_inr / 1e7
        return df
