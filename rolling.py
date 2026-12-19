"""Rolling-return and day-by-day comparison of strategy variants with benchmarks (used by the dashboard page
"Rolling returns"). All inputs are daily simple returns on the same trading days, one column per series."""
from __future__ import annotations

import numpy as np
import pandas as pd

import backtest as bt


def index_returns(dates: pd.DatetimeIndex, close: pd.Series) -> pd.Series:
    """Daily returns of an index on the given trading days. Closes are carried forward over days the index has
    no quote (a holiday mismatch or data ending early counts as flat); the first day is measured from the last
    close before it."""
    close = close.sort_index().dropna()
    on = close.reindex(dates.union(close.index)).ffill()
    r = on.pct_change(fill_method=None).reindex(dates)
    before = close.loc[:dates[0] - pd.Timedelta(days=1)]
    r.iloc[0] = on.loc[dates[0]] / before.iloc[-1] - 1 if len(before) else 0.0
    return r.fillna(0.0)


def rolling_returns(r: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    """Return over the last `months` CALENDAR months ending on each trading day, in %.
    The start value is the close on or before the same date `months` earlier (the day before the first return
    counts as value 1). Rows before the first full window are dropped."""
    eq = (1 + r.fillna(0.0)).cumprod()
    t0 = r.index[0] - pd.Timedelta(days=1)
    eq0 = pd.concat([pd.DataFrame(1.0, index=[t0], columns=r.columns), eq])
    back_dates = eq.index - pd.DateOffset(months=months)
    back = eq0.reindex(back_dates, method="ffill").set_axis(eq.index)
    out = (eq / back - 1) * 100
    return out[back_dates >= t0]


def day_stats(s: pd.Series, b: pd.Series) -> dict:
    """Day-by-day comparison of two daily return series: share of days ahead / behind (ties count as neither)
    and the average gap on those days, in % points."""
    d = (s - b).dropna()
    return {"days": len(d), "days_ahead_%": (d > 0).mean() * 100, "days_behind_%": (d < 0).mean() * 100,
            "avg_gap_ahead_pts": d[d > 0].mean() * 100, "avg_gap_behind_pts": d[d < 0].mean() * 100}


def summary(r: pd.DataFrame, roll: pd.DataFrame, bench: str) -> pd.DataFrame:
    """One row per series: CAGR, max drawdown, Sharpe (rf 0), worst / median / best rolling return, share of
    rolling windows with a loss, and versus `bench`: share of windows ahead and of days ahead / behind."""
    rows = {}
    ann = bt.days_per_year(r.index)
    yrs = len(r) / ann
    for c in r.columns:
        eq = (1 + r[c]).cumprod()
        sd = r[c].std()
        row = {"CAGR_%": (eq.iloc[-1] ** (1 / yrs) - 1) * 100,
               "MaxDD_%": (eq / eq.cummax() - 1).min() * 100,
               "Sharpe": r[c].mean() / sd * np.sqrt(ann) if sd > 0 else np.nan,
               "Rs_1cr_becomes_cr": eq.iloc[-1],
               "worst_roll_%": roll[c].min(), "median_roll_%": roll[c].median(), "best_roll_%": roll[c].max(),
               "windows_with_loss_%": (roll[c] < 0).mean() * 100}
        if c != bench:
            ds = day_stats(r[c], r[bench])
            row.update({"windows_ahead_%": (roll[c] > roll[bench]).mean() * 100,
                        "days_ahead_%": ds["days_ahead_%"], "days_behind_%": ds["days_behind_%"],
                        "avg_gap_ahead_pts": ds["avg_gap_ahead_pts"], "avg_gap_behind_pts": ds["avg_gap_behind_pts"]})
        rows[c] = row
    return pd.DataFrame(rows).T


def calendar_returns(r: pd.DataFrame) -> pd.DataFrame:
    """Return in each calendar year (first and last years may be partial), in %."""
    return ((1 + r).groupby(r.index.year).prod() - 1) * 100


def yearly_vs(r: pd.DataFrame, roll: pd.DataFrame, strat: str, bench: str) -> pd.DataFrame:
    """Year-by-year table for one strategy column against one benchmark column: calendar returns and their
    difference; worst / median / best rolling return of each over the windows ENDING that year; share of those
    windows the strategy is ahead; share of trading days ahead / behind."""
    cal = calendar_returns(r[[strat, bench]])
    g = roll.groupby(roll.index.year)
    days = r.groupby(r.index.year).apply(lambda x: pd.Series(day_stats(x[strat], x[bench])))
    if isinstance(days, pd.Series):                     # pandas returns a stacked Series here
        days = days.unstack()
    out = pd.DataFrame({
        "Strategy %": cal[strat], "Benchmark %": cal[bench], "Difference (pts)": cal[strat] - cal[bench],
        "Strategy worst roll %": g[strat].min(), "Strategy median roll %": g[strat].median(),
        "Strategy best roll %": g[strat].max(),
        "Benchmark worst roll %": g[bench].min(), "Benchmark median roll %": g[bench].median(),
        "Benchmark best roll %": g[bench].max(),
        "Windows ahead %": g.apply(lambda x: (x[strat] > x[bench]).mean() * 100),
        "Days ahead %": days["days_ahead_%"], "Days behind %": days["days_behind_%"]})
    out.index.name = "Year"
    return out
