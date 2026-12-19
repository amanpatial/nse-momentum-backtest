"""Monthly cross-sectional momentum backtest on the adjusted OHLC database.

RULES: rank by trailing 3-month return; hold top 20 equal weight; month-end review;
holdings ranked 21-30 are kept (time to come back), sold only below rank 30; vacancies
are filled from the best-ranked non-held stocks. Liquidity filter, optional volatility
filter (drop the most volatile stocks before ranking), flat cost.
Signals use data up to the rebalance close; positions start the next trading day
(no lookahead).
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import pathlib

import duckdb
import numpy as np
import pandas as pd

import paths


@dataclass
class Cfg:
    """Strategy settings: ranking, portfolio size, liquidity/volatility filters, costs, dates."""
    lookback: int = 63         # ~3 months of trading days
    skip: int = 0              # skip the most recent N trading days in the signal (21 = "12-1" momentum)
    # --- ranking add-ons (all off by default = rank by plain ROC over `lookback`; see ranking_score) ---
    lookbacks: str = ""        # blend several lookbacks, e.g. "126,252" (6M + 12M); "" = just `lookback`
    risk_adjusted: bool = False  # divide each ROC by annualised volatility of daily returns (past 252 days)
    smoothness: bool = False   # add "frog in the pan" smoothness: sign(ROC) x (% up days - % down days)
    near_high: bool = False    # add closeness to the 52-week high: close / max close of the past 252 days
    review_days: int = 0       # review frequency: 0 = last trading day of each month; N = every N calendar days
                               # from the start date (first trading day on/after each date)
    top_n: int = 20            # portfolio size
    buffer: int = 30           # a holding is sold only if its rank falls below this
    min_adtv_cr: float = 0.5   # min 20d avg traded value, INR crore
    adtv_window: int = 20
    max_vol_pctile: float = 1.0  # volatility filter: keep stocks at or below this percentile of
                                 # trailing vol among eligible stocks (0.8 = drop top 20%); 1.0 = off
    vol_window: int = 63       # trading days for trailing annualised volatility
    vol_freq: str = "daily"    # volatility measure: "daily" / "weekly" (5-trading-day) return std over vol_window
                               # trading days, or "tv_month" / "tv_week": TradingView screener "Volatility M / W"
                               # (mean daily (high-low)/low % over 30 / 7 calendar days; vol_window ignored)
    vol_exit: bool = True      # True: a holding that becomes too volatile is sold at the review. False: the
                               # volatility filter blocks NEW entries only; holdings stay ranked (rank/buffer rule)
    segment: str = "all"       # size segment to trade: "all", "large", "mid" or "small"
    segment_method: str = "official"  # "official": today's NSE Nifty 100 / Midcap 150 / Smallcap 250
                                      # lists (look-ahead bias); "liquidity": rank by 20d traded value
                                      # at each review, top 100 / next 150 / rest (point-in-time)
    vr_min: float = 0.0        # volume filter for NEW entries: buy only if avg volume over vr_short days /
                               # avg over vr_long days > vr_min (0 = off; V1 1.0, V2 1.2, V3 1.5). Holdings exempt.
    vr_short: int = 20         # trading days, short volume average
    vr_long: int = 60          # trading days, long volume average (includes the short window)
    vr_max_rank: int = 0       # new entries must also rank within this overall ROC rank (0 = any rank)
    market_ema: int = 0        # market filter: hold cash while the index closes below its N-day EMA (0 = off)
    market_index: str = "nifty50"   # index for the filter: "nifty50" or "nifty500"
    market_check: str = "daily"     # "daily": act the day after any close below/above the EMA;
                                    # "monthly": only check at the reviews (month-end or every review_days)
    cash_rate: float = 0.06    # annual return on cash while out of the market (deposit / liquid fund)
    cash_source: str = ""      # "" = cash earns cash_rate; "us_tbill" = the daily 13-week US T-bill yield (fx.tbill_daily)
    cost_bps: float = 40.0     # per unit of one-way turnover (fees+STT+impact)
    exclude: str = ""          # symbols left out of the universe, joined by "|" (e.g. world indices in high-inflation
                               # currencies); they are never ranked and leave the benchmarks too. "" = keep all
    start: str = "2016-04-01"
    end: str | None = None


def load_panel(db_path):
    """Load adjusted closes and traded value from DuckDB as date x symbol tables."""
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute("select date, symbol, adj_close, turnover from ohlc").df()
    con.close()
    px = df.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    to = df.pivot(index="date", columns="symbol", values="turnover").sort_index()
    return px, to


EXIT_INELIGIBLE = "ineligible (illiquid / unpriced / too volatile)"   # trade-log exit reason


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month in the index (the default review dates)."""
    return index.to_series().groupby([index.year, index.month]).tail(1).index


def every_n_days(dates: pd.DatetimeIndex, start, n: int) -> list:
    """Review dates: first trading day on/after start, then every n calendar days."""
    out, t = [], pd.Timestamp(start)
    while True:
        later = dates[dates >= t]
        if not len(later):
            return out
        out.append(later[0])
        t = later[0] + pd.Timedelta(days=n)


def review_dates(index: pd.DatetimeIndex, cfg: Cfg) -> pd.DatetimeIndex:
    """Review dates for cfg: month-ends (review_days == 0) or every review_days calendar days,
    anchored at cfg.start (or the first date in the data, if later)."""
    if not cfg.review_days:
        return month_ends(index)
    return pd.DatetimeIndex(every_n_days(index, max(pd.Timestamp(cfg.start), index[0]), cfg.review_days))


def signals(px: pd.DataFrame, to: pd.DataFrame, cfg: Cfg, high: pd.DataFrame | None = None,
            low: pd.DataFrame | None = None):
    """Inputs for ranking: gap-filled prices, momentum signal, ADTV (Rs crore), volatility (None if off).
    Every engine (run, trade export, stop-loss simulator) uses this, so they rank identically.
    high / low are needed only for the TradingView volatility measures (vol_freq "tv_month" / "tv_week")."""
    px_f = px.ffill(limit=5)  # bridge short gaps only; longer gaps = suspended
    sig = ranking_score(px_f, cfg)
    adtv = to.rolling(cfg.adtv_window, min_periods=cfg.adtv_window // 2).mean() / 1e7
    vol = volatility(px_f, cfg, high, low) if cfg.max_vol_pctile < 1.0 else None
    return px_f, sig, adtv, vol


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per date (row), clipped at +/-3 like NSE's momentum indices."""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0).clip(-3, 3)


def ranking_lookbacks(cfg: Cfg) -> list:
    """Lookbacks (trading days) used for ranking: cfg.lookbacks if set, else [cfg.lookback]."""
    return [int(x) for x in str(cfg.lookbacks).split(",") if x.strip()] or [cfg.lookback]


def ranking_score(px_f: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """Score used to rank stocks (higher = better); only past data at each date.
    Default (no add-ons): plain ROC = close(t - skip) / close(t - lookback) - 1, exactly as before.
    Add-ons, each a component z-scored across stocks per date, then averaged:
      * lookbacks "126,252": one ROC component per lookback (6M and 12M)
      * risk_adjusted: each ROC divided by annualised std of daily returns over the past 252 days
        (as NSE's Nifty200 Momentum 30 index does)
      * smoothness ("frog in the pan", Da-Gurun-Warachka 2014): sign(ROC) x (share of up days - share of down
        days) over the longest lookback; rising on many small up days scores higher than a few jumps
      * near_high (George-Hwang 2004): close / highest close of the past 252 days (1.0 = at the high)
    A stock needs every component to have a score."""
    lbs = ranking_lookbacks(cfg)
    ret = px_f.pct_change(fill_method=None)
    vol = ret.rolling(252, min_periods=200).std() * np.sqrt(252) if cfg.risk_adjusted else None
    mom = []
    for lb in lbs:
        roc = px_f.shift(cfg.skip) / px_f.shift(lb) - 1
        mom.append(roc / vol if vol is not None else roc)
    extra = []
    if cfg.smoothness:
        lb, r = max(lbs), ret.shift(cfg.skip)
        n = r.notna().rolling(lb - cfg.skip, min_periods=int((lb - cfg.skip) * 0.8)).sum()
        up = (r > 0).rolling(lb - cfg.skip).sum() / n
        down = (r < 0).rolling(lb - cfg.skip).sum() / n
        roc_long = px_f.shift(cfg.skip) / px_f.shift(lb) - 1
        extra.append(np.sign(roc_long) * (up - down))          # = -ID in the paper: higher = smoother
    if cfg.near_high:
        extra.append(px_f / px_f.rolling(252, min_periods=200).max())
    if len(mom) == 1 and not extra:
        return mom[0]                    # one lookback, no add-ons: plain (or risk-adjusted) ROC, no z-scoring
    comps = [zscore(m) for m in mom] + [zscore(e) for e in extra]
    total = comps[0]
    for x in comps[1:]:
        total = total + x                                       # NaN if any component is missing
    return total / len(comps)


TV_VOL_DAYS = {"tv_month": 30, "tv_week": 7}   # TradingView screener Volatility M / W windows, calendar days


def tv_volatility(high: pd.DataFrame, low: pd.DataFrame, days: int) -> pd.DataFrame:
    """TradingView screener "Volatility" (support article 43000635876): for each date, the mean of the daily range
    (high - low) / |low| x 100 over the bars in the last `days` CALENDAR days (30 = Volatility M, 7 = W).
    A daily %, not annualised. Needs at least a third of the expected bars (e.g. 7 of ~21 for a month)."""
    rng = (high - low) / low.abs() * 100
    return rng.rolling(f"{days}D", min_periods=max(2, round(days * 252 / 365 / 3))).mean()


def volatility(px_f: pd.DataFrame, cfg: Cfg, high: pd.DataFrame | None = None,
               low: pd.DataFrame | None = None) -> pd.DataFrame:
    """Trailing annualised volatility over the last cfg.vol_window trading days (needs 80% of the data).
    daily : std of the daily returns in the window x sqrt(252).
    weekly: std of the non-overlapping 5-trading-day returns ending on each date
            (d-5..d, d-10..d-5, ...; round(vol_window / 5) of them, 63 days -> 13 weeks) x sqrt(52).
            Weeks are anchored on the review date itself, so no future data is used.
    tv_month / tv_week: TradingView screener Volatility M / W (tv_volatility); needs high and low."""
    if cfg.vol_freq in TV_VOL_DAYS:
        if high is None or low is None:
            raise ValueError(f"vol_freq={cfg.vol_freq!r} needs daily high and low prices (pass high=, low=)")
        return tv_volatility(high.reindex(px_f.index), low.reindex(px_f.index), TV_VOL_DAYS[cfg.vol_freq])
    if cfg.vol_freq == "daily":
        r = px_f.pct_change(fill_method=None)
        return r.rolling(cfg.vol_window, min_periods=int(cfg.vol_window * 0.8)).std() * np.sqrt(252)
    if cfg.vol_freq == "weekly":
        n = max(round(cfg.vol_window / 5), 2)
        r5 = px_f / px_f.shift(5) - 1
        weeks = [r5.shift(5 * k) for k in range(n)]
        cnt = sum(w.notna().astype(int) for w in weeks)
        mean = sum(w.fillna(0.0) for w in weeks) / cnt
        var = sum(((w - mean) ** 2).fillna(0.0) for w in weeks) / (cnt - 1)
        return (np.sqrt(var) * np.sqrt(52)).where(cnt >= int(n * 0.8))
    raise ValueError(f"vol_freq must be daily, weekly, tv_month or tv_week, got {cfg.vol_freq!r}")


SEGMENT_BANDS = {"large": (1, 100), "mid": (101, 250), "small": (251, 10**9)}   # same bands as NSE
SEGMENTS_CSV = paths.SEGMENTS_CSV       # official lists, written by `python pipeline.py segments`
_official: dict = {}


def official_symbols(segment: str) -> set:
    """Symbols in one official NSE segment ("large" / "mid" / "small"), read once from SEGMENTS_CSV."""
    key = (str(SEGMENTS_CSV), segment)
    if key not in _official:
        if not pathlib.Path(SEGMENTS_CSV).exists():
            raise FileNotFoundError(f"{SEGMENTS_CSV} not found: run `python pipeline.py segments`")
        df = pd.read_csv(SEGMENTS_CSV)
        _official[key] = set(df.loc[df["segment"] == segment, "symbol"])
    return _official[key]


def in_segment(d, adtv: pd.DataFrame, px: pd.DataFrame, cfg: Cfg) -> pd.Series | None:
    """Boolean per stock: in cfg.segment on review date d. None when cfg.segment == "all" (no filter).
    official : today's NSE list (same answer on every date).
    liquidity: rank priced stocks by 20d average traded value on d; large = 1-100, mid = 101-250,
               small = 251+. Uses only data known on d, so no look-ahead."""
    if cfg.segment == "all":
        return None
    if cfg.segment not in SEGMENT_BANDS:
        raise ValueError(f"segment must be all/large/mid/small, got {cfg.segment!r}")
    if cfg.segment_method == "official":
        return pd.Series(px.columns.isin(official_symbols(cfg.segment)), index=px.columns)
    if cfg.segment_method == "liquidity":
        rank = adtv.loc[d].where(px.loc[d].notna()).rank(ascending=False, method="first")
        lo, hi = SEGMENT_BANDS[cfg.segment]
        return (rank >= lo) & (rank <= hi)
    raise ValueError(f"segment_method must be official/liquidity, got {cfg.segment_method!r}")


def market_on(dates: pd.DatetimeIndex, close: pd.Series, cfg: Cfg) -> pd.Series:
    """True on days the market filter allows holding stocks: index close >= its cfg.market_ema-day EMA.
    Signal at each close (or only at month-end reviews if market_check == "monthly"); the caller applies it
    from the next day. Strategy days missing from the index series reuse the last known signal.
    "monthly" checks only on review dates (month-ends, or every cfg.review_days days)."""
    ema = close.ewm(span=cfg.market_ema, adjust=False).mean()
    on = (close >= ema).reindex(dates, method="ffill")
    if cfg.market_check == "monthly":
        on = on.where(dates.isin(review_dates(dates, cfg))).ffill()
    elif cfg.market_check != "daily":
        raise ValueError(f"market_check must be daily/monthly, got {cfg.market_check!r}")
    return on.fillna(True).astype(bool)


def ranked_eligible(d, sig: pd.DataFrame, adtv: pd.DataFrame, px: pd.DataFrame,
                    vol: pd.DataFrame | None, cfg: Cfg, held=None) -> pd.Series:
    """Eligible stocks on review date d, sorted by signal (best first).
    Eligible = priced on d, has a signal, 20d ADTV >= min_adtv_cr, and (if the volatility filter
    is on) trailing vol <= the max_vol_pctile percentile of the liquid stocks' vol on d, and in
    cfg.segment (if not "all"). A holding that fails a filter is no longer eligible, so it is sold.
    held: current holdings; with cfg.vol_exit False they skip the volatility test (all other tests still
    apply), so they keep their rank among the low-volatility stocks and follow the rank/buffer rule."""
    s = sig.loc[d]
    ok = (adtv.loc[d] >= cfg.min_adtv_cr) & s.notna() & px.loc[d].notna()
    seg = in_segment(d, adtv, px, cfg)
    if seg is not None:
        ok &= seg
    if vol is not None and cfg.max_vol_pctile < 1.0:
        v = vol.loc[d]
        cap = v[ok].quantile(cfg.max_vol_pctile)
        calm = v.notna() & (v <= cap)
        if not cfg.vol_exit and held:
            calm |= v.index.isin(list(held))
        ok &= calm
    return s[ok].sort_values(ascending=False)


def ineligible_reason(d, sym: str, sig: pd.DataFrame, adtv: pd.DataFrame, px: pd.DataFrame,
                      vol: pd.DataFrame | None, cfg: Cfg) -> str:
    """Which eligibility rule a stock failed on review date d (same tests, same order as ranked_eligible)."""
    if pd.isna(px.at[d, sym]):
        return "ineligible: no price that day (suspended / delisted)"
    if pd.isna(sig.at[d, sym]):
        return "ineligible: no momentum signal (price history gap)"
    if not adtv.at[d, sym] >= cfg.min_adtv_cr:
        return f"ineligible: illiquid (20d avg traded value {adtv.at[d, sym]:.2f} cr < {cfg.min_adtv_cr:g} cr)"
    seg = in_segment(d, adtv, px, cfg)
    if seg is not None and not seg.get(sym, False):
        return f"ineligible: left the {cfg.segment} segment"
    if vol is not None and cfg.max_vol_pctile < 1.0:
        ok = (adtv.loc[d] >= cfg.min_adtv_cr) & sig.loc[d].notna() & px.loc[d].notna()
        if seg is not None:
            ok &= seg
        cap = vol.loc[d][ok].quantile(cfg.max_vol_pctile)
        v = vol.at[d, sym]
        if pd.isna(v):
            return "ineligible: no volatility value (price history gap)"
        if v > cap:
            fmt = (lambda x: f"{x:.2f}% a day") if cfg.vol_freq in TV_VOL_DAYS else (lambda x: f"{x * 100:.1f}% a year")
            return f"ineligible: too volatile ({fmt(v)} > cut-off {fmt(cap)}, most volatile {1 - cfg.max_vol_pctile:.0%})"
    return EXIT_INELIGIBLE


def select_holdings(held: set, ranked: list, top_n: int, buffer: int, entry_ok: set | None = None) -> list:
    """Monthly churn with a buffer band.
    ranked: eligible symbols, best first (rank 1 = best 3M return).
    1. Keep every current holding whose rank is within `buffer` (ranks 21-30 get time to
       come back); sell holdings ranked below `buffer` or no longer eligible/priced.
    2. Fill vacancies up to `top_n` with the best-ranked stocks not already held.
    entry_ok: if given, only these symbols may be bought as new entries (e.g. the volume filter); a slot with
    no qualifying stock stays empty. Current holdings are never tested against it.
    First month (nothing held) = plain top_n. Never holds more than top_n."""
    rank = {s: i + 1 for i, s in enumerate(ranked)}
    keep = [s for s in held if rank.get(s, 10**9) <= buffer]
    keep.sort(key=rank.get)
    keep = keep[:top_n]
    for s in ranked:
        if len(keep) >= top_n:
            break
        if s not in keep and (entry_ok is None or s in entry_ok):
            keep.append(s)
    return keep


def load_volume(db_path):
    """Split/bonus-adjusted daily volume (shares) as a date x symbol table (for the volume-ratio entry filter)."""
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("select date, symbol, adj_volume from ohlc").df()
    con.close()
    return df.pivot(index="date", columns="symbol", values="adj_volume").sort_index()


def volume_ratio(volume: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """avg volume of the last vr_short trading days / avg of the last vr_long (both up to and including the date).
    Needs 80% of each window; a zero long average gives NaN (fails the filter)."""
    short = volume.rolling(cfg.vr_short, min_periods=int(cfg.vr_short * 0.8)).mean()
    long_ = volume.rolling(cfg.vr_long, min_periods=int(cfg.vr_long * 0.8)).mean()
    return short / long_.where(long_ > 0)


def entry_allowed(d, ranked: pd.Series, vr: pd.DataFrame | None, cfg: Cfg) -> set | None:
    """Symbols that may be bought as NEW entries on review date d (None = no entry filter).
    ranked: ranked_eligible output. Volume ratio must be > cfg.vr_min; with vr_max_rank also rank <= vr_max_rank."""
    if vr is None or not cfg.vr_min:
        return None
    syms = ranked.index if not cfg.vr_max_rank else ranked.index[:cfg.vr_max_rank]
    v = vr.loc[d].reindex(syms) if d in vr.index else pd.Series(np.nan, index=syms)
    return set(v.index[v > cfg.vr_min])


def entry_volume(volume: pd.DataFrame | None, index: pd.DatetimeIndex, cfg: Cfg) -> pd.DataFrame | None:
    """Volume-ratio table aligned to the price dates, or None when the filter is off."""
    if not cfg.vr_min:
        return None
    if volume is None:
        raise ValueError("cfg.vr_min > 0 (volume entry filter) needs daily volume (pass volume=, see load_volume)")
    return volume_ratio(volume, cfg).reindex(index)


def load_high_low(db_path):
    """Adjusted daily high and low as date x symbol tables (for the TradingView volatility measures)."""
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("select date, symbol, adj_high, adj_low from ohlc").df()
    con.close()
    return (df.pivot(index="date", columns="symbol", values="adj_high").sort_index(),
            df.pivot(index="date", columns="symbol", values="adj_low").sort_index())


def days_per_year(index: pd.DatetimeIndex) -> int:
    """Rows per year of a daily calendar, for annualising: 261 for a weekday calendar (world indices: every
    Monday-Friday, holidays filled), else 252 (exchange trading days)."""
    years = pd.Series(1, index=index).groupby(index.year).size()
    full = years.iloc[1:-1] if len(years) > 2 else years
    return 261 if len(full) and full.median() >= 258 else 252


def cash_daily(cfg: Cfg, index: pd.DatetimeIndex) -> pd.Series:
    """Daily return of cash on each date: cfg.cash_rate, or the US T-bill yield when cfg.cash_source = "us_tbill"."""
    if cfg.cash_source == "us_tbill":
        import fx
        return fx.tbill_daily(index)
    return pd.Series((1 + cfg.cash_rate) ** (1 / days_per_year(index)) - 1, index=index)


def restrict(cfg: Cfg, *frames):
    """The date x symbol tables without the symbols in cfg.exclude and without dates after cfg.end (so a run, its
    trades and open positions stop on that date); None passes through. A tuple in the same order."""
    out = set(filter(None, cfg.exclude.split("|")))
    res = []
    for f in frames:
        if f is not None and out:
            f = f.drop(columns=[c for c in f.columns if c in out])
        if f is not None and cfg.end:
            f = f.loc[:pd.Timestamp(cfg.end)]
        res.append(f)
    return tuple(res)


def run(px: pd.DataFrame, to: pd.DataFrame, cfg: Cfg, index_close: pd.Series | None = None,
        high: pd.DataFrame | None = None, low: pd.DataFrame | None = None, volume: pd.DataFrame | None = None):
    """Run the momentum backtest (reviews at month-end or every cfg.review_days days); return daily net/gross/benchmark returns and positions.
    With cfg.market_ema > 0 the portfolio moves to cash (earning cfg.cash_rate) while the market filter is
    off; index_close overrides the cached index (used by tests). volume is needed only with cfg.vr_min > 0."""
    px, to, high, low, volume = restrict(cfg, px, to, high, low, volume)
    px_f, sig, adtv, vol = signals(px, to, cfg, high, low)
    vr = entry_volume(volume, px.index, cfg)
    ret = px_f.pct_change(fill_method=None)

    reb = review_dates(px.index, cfg)
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    members = pd.DataFrame(np.nan, index=px.index, columns=px.columns)   # segment membership per review
    held: set = set()
    for d in reb:
        seg = in_segment(d, adtv, px, cfg)
        if seg is not None:
            members.loc[d] = seg.astype(float)
        s = ranked_eligible(d, sig, adtv, px, vol, cfg, held)
        if len(s) < cfg.buffer:
            continue
        held = set(select_holdings(held, list(s.index), cfg.top_n, cfg.buffer, entry_allowed(d, s, vr, cfg)))
        w.loc[d] = 0.0
        if held:
            w.loc[d, list(held)] = 1.0 / len(held)  # equal weight, reset each month-end
    pos = w.ffill().fillna(0.0).shift(1).fillna(0.0)  # trade the day after signal
    first = (pos.abs().sum(axis=1) > 0).idxmax() if pos.abs().values.any() else px.index[0]  # first position

    cash = pd.Series(0.0, index=px.index)
    if cfg.market_ema:
        if index_close is None:
            import ingest
            index_close = ingest.load_index(cfg.market_index)
        on = market_on(px.index, index_close, cfg).shift(1, fill_value=True)   # act the day after the signal
        pos = pos.mul(on.astype(float), axis=0)
        cash = (1.0 - pos.sum(axis=1)).clip(lower=0.0) * cash_daily(cfg, px.index)

    gross = (pos * ret.fillna(0.0)).sum(axis=1) + cash
    turn = pos.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turn * cfg.cost_bps / 1e4
    if cfg.segment == "all":
        bench = ret.mean(axis=1)  # equal-weight universe, daily rebalanced
    else:                         # same segment only; membership as of the previous review (no look-ahead)
        seg_mask = members.ffill().shift(1).fillna(0.0).astype(bool)
        bench = ret.where(seg_mask).mean(axis=1)

    out = pd.DataFrame({"net": net, "gross": gross, "bench": bench, "turnover": turn})
    if cfg.market_ema:
        out["invested"] = pos.sum(axis=1)       # share of capital in stocks (0 = all cash)
    out = out.loc[max(pd.Timestamp(cfg.start), first):cfg.end]
    bh_px = px if cfg.segment == "all" else px.loc[:, seg_mask.loc[out.index[0]]]   # segment at the start
    out.insert(3, "buy_hold", buy_and_hold(bh_px, out.index))
    return out, pos


def buy_and_hold(px: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    """Daily returns of: split capital equally across every stock priced on the close before
    idx[0], then never trade again (weights drift, no costs). A stock that stops trading keeps
    its last price (value frozen, as if held in cash)."""
    pos = px.index.get_loc(idx[0])
    base = px.index[max(pos - 1, 0)]
    pf = px.ffill()
    cols = pf.columns[pf.loc[base].notna()]
    value = (pf.loc[base:, cols] / pf.loc[base, cols]).mean(axis=1)
    return value.pct_change().reindex(idx)


def stats(r: pd.Series, ann: int | None = None) -> dict:
    """CAGR, annualised volatility, Sharpe (rf=0) and max drawdown of a daily return series.
    ann = rows per year (default: days_per_year of the series' dates)."""
    r = r.dropna()
    ann = ann or days_per_year(r.index)
    eq = (1 + r).cumprod()
    vol = r.std() * np.sqrt(ann)
    return {
        "CAGR": float(eq.iloc[-1] ** (ann / len(r)) - 1),
        "Vol": float(vol),
        "Sharpe(rf=0)": float(r.mean() * ann / vol) if vol else float("nan"),
        "MaxDD": float((eq / eq.cummax() - 1).min()),
    }


def stats_row(r: pd.Series) -> dict:
    """stats() rounded for result tables (percentages x100), plus what Rs 1 cr becomes."""
    s = stats(r)
    return {"CAGR_%": round(s["CAGR"] * 100, 1), "Vol_%": round(s["Vol"] * 100, 1),
            "Sharpe": round(s["Sharpe(rf=0)"], 2), "MaxDD_%": round(s["MaxDD"] * 100, 1),
            "1cr_becomes_cr": round(float((1 + r.fillna(0.0)).prod()), 2)}


def add_trade_pnl(td: pd.DataFrame, cost_bps: float, last_date) -> pd.DataFrame:
    """Add gross/net P&L % (cost charged on entry and exit) and holding days; open trades run to last_date."""
    c = cost_bps / 1e4
    td["gross_pnl_pct"] = (td["exit_price"] / td["entry_price"] - 1) * 100
    td["net_pnl_pct"] = (td["exit_price"] * (1 - c) / (td["entry_price"] * (1 + c)) - 1) * 100
    end = pd.to_datetime(td["sell_date"]).fillna(last_date)
    td["holding_days"] = (end - pd.to_datetime(td["buy_date"])).dt.days
    td[["gross_pnl_pct", "net_pnl_pct"]] = td[["gross_pnl_pct", "net_pnl_pct"]].round(2)
    return td


RET_COLS = {"net": "strategy_net", "gross": "strategy_gross",
            "buy_hold": "buy_and_hold", "bench": "benchmark_equal_weight"}


def year_end_values(out: pd.DataFrame, capital_cr: float = 1.0) -> pd.DataFrame:
    """Value (INR crore) of `capital_cr` invested at the start, at each year-end and the last day."""
    eq = (1 + out[list(RET_COLS)].fillna(0.0)).cumprod() * capital_cr
    return eq.groupby(eq.index.year).last().rename(columns=RET_COLS)


def report(out: pd.DataFrame, cfg: Cfg) -> dict:
    """Summary dict (config, period, stats per return series, Rs 1 cr outcome, turnover) for JSON."""
    final = year_end_values(out).iloc[-1]
    ann = days_per_year(out.index)
    return {
        "config": asdict(cfg),
        "period": {"start": str(out.index[0].date()), "end": str(out.index[-1].date()),
                   "years": round(len(out) / ann, 2)},
        **{name: stats(out[col]) for col, name in RET_COLS.items()},
        "rs_1cr_becomes_cr": {k: round(float(v), 2) for k, v in final.items()},
        "avg_annual_turnover_x": float(out["turnover"].mean() * ann),
    }
