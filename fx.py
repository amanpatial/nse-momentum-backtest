"""USD exchange rates from Yahoo Finance, for converting the world indices to US dollars (world_import.py).

Yahoo ticker "XXX=X" = units of currency XXX per 1 USD (INR=X ~ 92). An index in USD = local close / that rate.
The raw download is cached in data/fx_usd_yahoo.csv (refresh with `python world_import.py --refresh-fx`).

Yahoo FX history has bad ticks: x500-x1000 prints (COP, VND, PKR) and one-day jumps that revert the next day
(INR 50 -> 52.49 -> 49.39 -> 52.49 -> 49.5 in Jan 2012; EUR, JPY, THB, MYR in 2006-2008), and stale wrong values
repeated for a few days (IDR 9612 for 3 days in Nov 2013). clean() drops a run of 1-3 rates that jumps away and
comes back (see clean). A real step (CHF Jan 2015, ARS Dec 2023, TRY 2018/2021, LKR 2022) is kept: the rates
after it hold the new level. Yahoo dates some steps a day late (ARS devaluation 13 Dec 2023 shown on 14 Dec). Gaps (no rate) are filled with the last rate for up to 5 trading days only; longer gaps stay
empty, so the index has no USD price there (BRL: Yahoo has no data from Aug 2004 to Mar 2006).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import paths

FX_CACHE = paths.DATA_DIR / "fx_usd_yahoo.csv"
FILL_LIMIT = 5


def download(currencies: list, start: str = "2000-01-01", dest=FX_CACHE) -> pd.DataFrame:
    """Download daily closes of XXX=X for each currency from Yahoo (needs yfinance) and cache them; columns = codes."""
    import yfinance as yf
    d = yf.download([f"{c}=X" for c in currencies], start=start, auto_adjust=False, progress=False)["Close"]
    d.columns = [c.replace("=X", "") for c in d.columns]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = d.rename_axis("date").sort_index()
    d.to_csv(dest)
    print(f"downloaded {len(d.columns)} USD exchange rates from Yahoo -> {dest}")
    return d


def load(currencies: list, refresh: bool = False) -> pd.DataFrame:
    """Raw rates (local currency per USD) for the currencies, from the cache (downloaded if missing or refresh)."""
    need = sorted(set(currencies) - {"USD"})
    if not refresh and FX_CACHE.exists():
        d = pd.read_csv(FX_CACHE, index_col="date", parse_dates=True)
        if set(need) <= set(d.columns):
            return d[need]
    return download(need)[need]


def clean(s: pd.Series) -> tuple[pd.Series, int]:
    """One currency's rates without bad ticks (see module doc); returns (clean series, number of rates dropped).
    A run of 1-3 rates is a bad tick when every rate in it is on the same side of BOTH the rate before and the rate
    after the run, by more than max(2%, 6 x the usual daily move), while those two rates agree with each other (they
    differ by less than half that jump): the rate jumps away and comes back. A real step (CHF Jan 2015) does not
    come back, so it is kept."""
    s = s[s > 0].dropna()
    n0 = len(s)
    for _ in range(3):                                   # a few passes: neighbouring bad ticks hide each other
        v = np.log(s.to_numpy())
        usual = pd.Series(np.abs(np.diff(v, prepend=v[0]))).rolling(250, min_periods=20).median().bfill().to_numpy()
        thr = np.maximum(0.02, 6 * usual)
        bad = np.zeros(len(v), bool)
        for run in (1, 2, 3):
            for t in range(1, len(v) - run):
                if bad[t - 1]:
                    continue
                seg, p, n = v[t:t + run], v[t - 1], v[t + run]
                dp, dn = seg - p, seg - n
                jump = min(np.abs(dp).min(), np.abs(dn).min())
                side = np.sign(dp[0])
                if (jump > thr[t] and (np.sign(dp) == side).all() and (np.sign(dn) == side).all()
                        and abs(p - n) < jump / 2):
                    bad[t:t + run] = True
        if not bad.any():
            break
        s = s[~bad]
    return s, n0 - len(s)


def rates(currencies: list, calendar: pd.DatetimeIndex, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """Clean rates on `calendar` (last rate carried over at most FILL_LIMIT trading days); notes per currency."""
    raw = load(currencies, refresh)
    out, notes = {}, {}
    for c in raw.columns:
        s, dropped = clean(raw[c])
        idx = calendar.union(s.index)
        out[c] = s.reindex(idx).ffill(limit=FILL_LIMIT).reindex(calendar)
        gaps = s.index.to_series().diff().dt.days
        long_gaps = [f"{(d - pd.Timedelta(days=int(g))).date()} to {d.date()}" for d, g in gaps[gaps > 10].items()]
        notes[c] = "; ".join(filter(None, [
            f"FX from {s.index[0].date()}",
            f"{dropped} bad FX ticks dropped" if dropped else "",
            f"no FX (no USD price) {', '.join(long_gaps)}" if long_gaps else ""]))
    return pd.DataFrame(out, index=calendar), notes


TBILL_CACHE = paths.DATA_DIR / "us_tbill_yahoo.csv"


def tbill_daily(calendar: pd.DatetimeIndex, refresh: bool = False) -> pd.Series:
    """Daily return of US dollar cash on `calendar`: the 13-week US T-bill yield (Yahoo ^IRX, % a year, cached in
    data/us_tbill_yahoo.csv) compounded over 252 trading days; the last yield is carried over gaps."""
    if refresh or not TBILL_CACHE.exists():
        import yfinance as yf
        d = yf.download("^IRX", start="1990-01-01", auto_adjust=False, progress=False)["Close"].iloc[:, 0]
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        d.rename("tbill_pct").rename_axis("date").dropna().to_csv(TBILL_CACHE)
    y = pd.read_csv(TBILL_CACHE, index_col="date", parse_dates=True)["tbill_pct"]
    y = y.reindex(calendar.union(y.index)).ffill().reindex(calendar).bfill().clip(lower=0.0)
    return (1 + y / 100) ** (1 / 252) - 1


def usd_inr(calendar: pd.DatetimeIndex) -> pd.Series:
    """Rupees per US dollar on `calendar` (Yahoo INR=X, cleaned; the last rate is carried over any gap)."""
    raw = load(["INR"])["INR"]
    s, _ = clean(raw)
    return s.reindex(calendar.union(s.index)).ffill().reindex(calendar).bfill()
