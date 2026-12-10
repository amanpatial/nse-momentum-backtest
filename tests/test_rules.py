"""Unit tests for the buffer-band selection rule (top 20, sell only below rank 30) and the volatility filter.

Run: python -m pytest tests/   or   python tests/test_rules.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # import the repo-root modules

from backtest import select_holdings  # noqa: E402

N, B = 20, 30
universe = [f"S{i:02d}" for i in range(1, 61)]            # S01 = rank 1


def test_first_month_is_plain_top_n():
    """With nothing held yet, the portfolio is simply the top 20 by rank."""
    assert select_holdings(set(), universe, N, B) == universe[:20]


def test_holding_at_rank_21_to_30_is_kept():
    """A holding that slips to rank 21-30 (including exactly 30) is kept, not sold."""
    held = set(universe[:20])
    # S05 drops to rank 25, S01 to rank 30 (boundary), others shuffle up
    ranked = [s for s in universe if s not in ("S05", "S01")]
    ranked = ranked[:24] + ["S05"] + ranked[24:28] + ["S01"] + ranked[28:]
    r = {s: i + 1 for i, s in enumerate(ranked)}
    assert r["S05"] == 25 and r["S01"] == 30
    out = select_holdings(held, ranked, N, B)
    assert "S05" in out and "S01" in out                    # kept, no forced sell
    assert len(out) == N and len(set(out)) == N


def test_holding_below_30_is_sold_and_replaced_by_best_non_held():
    """A holding that falls below rank 30 is sold and its slot goes to the best stock not held."""
    held = set(universe[:20])
    ranked = [s for s in universe if s != "S03"]
    ranked = ranked[:30] + ["S03"] + ranked[30:]            # S03 now rank 31
    out = select_holdings(held, ranked, N, B)
    assert "S03" not in out
    assert "S21" in out or ranked[20] in out                # best non-held fills the gap
    assert len(out) == N


def test_new_top20_entrant_waits_for_a_vacancy():
    """A new top-20 stock is not bought while all 20 holdings are still within rank 30."""
    held = set(universe[:20])
    ranked = ["S40"] + [s for s in universe if s != "S40"]  # S40 jumps to rank 1
    out = select_holdings(held, ranked, N, B)               # all 20 held still within 30
    assert "S40" not in out and set(out) == held


def test_unpriced_or_ineligible_holding_is_sold():
    """A holding missing from the ranked list (unpriced/illiquid/filtered) is sold and replaced."""
    held = set(universe[:20])
    ranked = [s for s in universe if s != "S10"]            # S10 missing/ineligible
    out = select_holdings(held, ranked, N, B)
    assert "S10" not in out and len(out) == N


def test_volatility_filter_drops_most_volatile():
    """Volatility filter removes the most volatile stocks and leaves the rest in signal order."""
    import pandas as pd
    from backtest import Cfg, ranked_eligible
    d = pd.Timestamp("2024-01-31")
    syms = [f"V{i}" for i in range(10)]
    one = lambda vals: pd.DataFrame([vals], index=[d], columns=syms)
    sig = one([0.9 - i * 0.1 for i in range(10)])           # V0 best signal
    adtv = one([1.0] * 10)
    px = one([100.0] * 10)
    vol = one([1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.25])   # V0 is the most volatile
    off = ranked_eligible(d, sig, adtv, px, vol, Cfg(max_vol_pctile=1.0))
    assert list(off.index) == syms                          # filter off: pure signal order
    on = ranked_eligible(d, sig, adtv, px, vol, Cfg(max_vol_pctile=0.8))
    assert "V0" not in on and "V8" not in on                # top 20% by vol removed
    assert list(on.index) == [s for s in syms if s not in ("V0", "V8")]   # rest keep signal order


def test_weekly_volatility_matches_hand_calculation():
    """Weekly volatility equals a hand-computed 13-week std x sqrt(52), and is NaN until enough history."""
    import numpy as np
    import pandas as pd
    from backtest import Cfg, volatility
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=120)
    px = pd.DataFrame({"A": 100 * np.cumprod(1 + rng.normal(0, 0.02, len(idx)))}, index=idx)
    v = volatility(px, Cfg(vol_window=63, vol_freq="weekly"))
    d = 100                                                  # check one date by hand
    a = px["A"].values
    weeks = [a[d - 5 * k] / a[d - 5 * k - 5] - 1 for k in range(13)]   # 13 weeks ending on day d
    assert abs(v["A"].iloc[d] - np.std(weeks, ddof=1) * np.sqrt(52)) < 1e-12
    assert v["A"].iloc[:50].isna().all()                     # not enough weeks yet
    daily = volatility(px, Cfg(vol_window=63, vol_freq="daily"))
    assert abs(v["A"].iloc[d] / daily["A"].iloc[d] - 1) < 0.6    # same order of magnitude


def _segment_inputs(n=300):
    """n stocks priced on one date; S000 has the highest traded value, then descending."""
    import pandas as pd
    d = pd.Timestamp("2024-01-31")
    syms = [f"S{i:03d}" for i in range(n)]
    one = lambda vals: pd.DataFrame([vals], index=[d], columns=syms)
    return d, syms, one([1.0] * n), one([float(n - i) for i in range(n)]), one([100.0] * n)


def test_liquidity_segments_use_nse_rank_bands():
    """Liquidity method: large = top 100 by traded value, mid = 101-250, small = 251+; 'all' = no filter."""
    from backtest import Cfg, in_segment, ranked_eligible
    d, syms, sig, adtv, px = _segment_inputs()
    assert in_segment(d, adtv, px, Cfg()) is None
    got = {seg: set(ranked_eligible(d, sig, adtv, px, None, Cfg(segment=seg, segment_method="liquidity")).index)
           for seg in ("large", "mid", "small")}
    assert got["large"] == set(syms[:100])
    assert got["mid"] == set(syms[100:250])
    assert got["small"] == set(syms[250:])


def test_official_segments_read_the_nse_lists():
    """Official method: only stocks listed under that segment in SEGMENTS_CSV are eligible."""
    import tempfile
    import pandas as pd
    import backtest as bt
    d, syms, sig, adtv, px = _segment_inputs(10)
    with tempfile.TemporaryDirectory() as tmp:
        f = pathlib.Path(tmp) / "segments.csv"
        pd.DataFrame({"symbol": ["S001", "S005", "S007"], "segment": ["large", "mid", "large"]}).to_csv(f, index=False)
        old, bt.SEGMENTS_CSV = bt.SEGMENTS_CSV, f
        try:
            large = bt.ranked_eligible(d, sig, adtv, px, None, bt.Cfg(segment="large", segment_method="official"))
            mid = bt.ranked_eligible(d, sig, adtv, px, None, bt.Cfg(segment="mid", segment_method="official"))
        finally:
            bt.SEGMENTS_CSV = old
    assert set(large.index) == {"S001", "S007"} and set(mid.index) == {"S005"}


def _market_inputs():
    """60 synthetic stocks over 300 days and an index that rises, then falls hard from day 200."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2023-01-02", periods=300)
    syms = [f"M{i:02d}" for i in range(60)]
    px = pd.DataFrame(100 * np.exp(rng.normal(0.0005, 0.02, (300, 60)).cumsum(0)), index=days, columns=syms)
    to = pd.DataFrame(1e8, index=days, columns=syms)                      # all liquid
    path = np.r_[np.linspace(100, 130, 200), np.linspace(130, 90, 100)]
    return px, to, pd.Series(path, index=days)


def test_market_filter_signal_flips_when_index_crosses_its_ema():
    """market_on: True while the index is at/above its EMA, False after it falls below."""
    from backtest import Cfg, market_on
    _, _, close = _market_inputs()
    on = market_on(close.index, close, Cfg(market_ema=20))
    assert on.iloc[150] and not on.iloc[-1]
    first_off = on.idxmin()
    assert close.index.get_loc(first_off) > 195                          # turns off soon after the peak


def test_market_filter_holds_cash_at_deposit_rate_and_charges_the_exit():
    """While the filter is off: no stocks, return = daily cash rate; the exit day pays the full sell cost."""
    import numpy as np
    from backtest import Cfg, run
    px, to, close = _market_inputs()
    base, _ = run(px, to, Cfg(start="2023-01-01", cost_bps=20))
    out, pos = run(px, to, Cfg(start="2023-01-01", cost_bps=20, market_ema=20, cash_rate=0.06), index_close=close)
    daily_cash = 1.06 ** (1 / 252) - 1
    off = out.index[out["invested"] == 0]
    assert len(off) > 50 and (pos.loc[off].sum(axis=1) == 0).all()
    exit_day = off[0]
    assert abs(out.loc[exit_day, "turnover"] - 1.0) < 1e-9                # sold the whole portfolio
    rest = off[1:]
    rest = rest[out.loc[rest, "turnover"] == 0]
    assert np.allclose(out.loc[rest, "net"], daily_cash)                  # pure cash return
    assert (out["bench"] == base["bench"]).all()                         # benchmarks unaffected
    same, _ = run(px, to, Cfg(start="2023-01-01", cost_bps=20, market_ema=0), index_close=close)
    assert same.equals(base)                                              # filter off = unchanged


def test_share_engine_market_filter_sells_all_and_buys_back():
    """stoploss_backtest.simulate with market=: all-True equals no filter; while False the book is cash
    earning cash_rate, exits are logged as 'market filter', and the first True close buys back in."""
    import numpy as np
    import pandas as pd
    from backtest import Cfg, month_ends
    from stoploss_backtest import simulate
    px, to, _ = _market_inputs()
    cfg = Cfg(lookback=20, cost_bps=20, cash_rate=0.06)
    reb = list(month_ends(px.index))
    base = simulate(px, px, px, to, cfg, 0.0, reb)
    same = simulate(px, px, px, to, cfg, 0.0, reb, pd.Series(True, index=px.index))
    assert base[0].equals(same[0])                                        # filter always on = unchanged
    on = pd.Series(True, index=px.index)
    off_days = px.index[150:170]
    on[off_days] = False
    ret, _, td = simulate(px, px, px, to, cfg, 0.0, reb, on)
    assert (td["exit_reason"] == "market filter").sum() == 20             # whole book sold on day 150
    daily_cash = 1.06 ** (1 / 252) - 1
    assert np.allclose(ret.loc[off_days[1:]], daily_cash)                 # pure cash while off
    back = px.index[170]
    assert (pd.to_datetime(td["ranking_date"]) == back).sum() == 20       # re-entry review on the first on-day


def test_review_days_schedule_and_run():
    """review_days = 0 reviews at month-ends; N reviews every N calendar days from the start date, and
    run() rebalances only on those dates."""
    import pandas as pd
    from backtest import Cfg, month_ends, review_dates, run
    px, to, _ = _market_inputs()
    assert review_dates(px.index, Cfg(start="2023-01-01")).equals(month_ends(px.index))
    rd = review_dates(px.index, Cfg(start="2023-03-01", review_days=15))
    assert rd[0] == pd.Timestamp("2023-03-01")
    assert all(14 <= g.days <= 17 for g in rd[1:] - rd[:-1])               # 15 days, rolled to a trading day
    out, pos = run(px, to, Cfg(start="2023-03-01", review_days=30, lookback=20, cost_bps=0))
    changed = pos.index[(pos.diff().abs().sum(axis=1) > 1e-12)]
    allowed = set(review_dates(px.index, Cfg(start="2023-03-01", review_days=30)))
    assert all(px.index[px.index.get_loc(d) - 1] in allowed for d in changed[1:])  # trades the day after a review


def test_tax_book_fifo_short_long_setoff_and_carry_forward():
    """FIFO lots split short/long-term gains; ST loss offsets LT gain; LT loss carries forward; exemption; cess."""
    from tax import TaxBook, TaxCfg, fy_of
    cfg = TaxCfg(stcg_rate=0.20, ltcg_rate=0.125, cess=0.04, ltcg_exemption_inr=0.0, capital_inr=1e7)
    b = TaxBook(cfg)
    b.buy("A", 10, 100.0, "2020-01-01")            # old lot
    b.buy("A", 10, 150.0, "2021-03-01")            # new lot
    b.sell("A", 15, 200.0, "2021-06-01")           # 10 long-term (+1000) then 5 short-term (+250), FIFO
    assert abs(b.lt - 1000) < 1e-9 and abs(b.st - 250) < 1e-9
    assert abs(b.close_year("FY2021-22") - (250 * 0.20 + 1000 * 0.125) * 1.04) < 1e-9
    b.sell("A", 5, 50.0, "2022-05-01")             # lot held 426 days: long-term loss -500
    b.buy("B", 10, 100.0, "2020-01-01")
    b.sell("B", 10, 130.0, "2022-06-01")           # long-term +300
    assert b.close_year("FY2022-23") == 0.0 and abs(b.cf_lt - 200) < 1e-9   # net LT loss 200 carried forward
    b.buy("C", 10, 100.0, "2023-04-10")
    b.sell("C", 10, 150.0, "2023-08-01")           # short-term +500: an LT loss cannot offset it
    assert abs(b.close_year("FY2023-24") - 500 * 0.20 * 1.04) < 1e-9 and abs(b.cf_lt - 200) < 1e-9
    b.buy("E", 10, 100.0, "2024-05-01"); b.sell("E", 10, 70.0, "2024-06-01")   # short-term loss -300
    b.buy("F", 10, 100.0, "2023-01-01"); b.sell("F", 10, 160.0, "2024-07-01")  # long-term +600
    tax = b.close_year("FY2024-25")                # ST loss offsets LT: 300 left, b/f LT loss 200 -> 100 taxable
    assert abs(tax - 100 * 0.125 * 1.04) < 1e-9 and b.cf_lt == 0 and b.cf_st == 0
    b2 = TaxBook(TaxCfg(ltcg_exemption_inr=125_000, capital_inr=1e7, cess=0.0))
    b2.buy("D", 1, 1.0, "2020-01-01"); b2.sell("D", 1, 1.0125, "2021-06-01")   # LT gain = exactly Rs 1.25 lakh
    assert abs(b2.close_year("FY2021-22")) < 1e-12                        # fully exempt
    assert fy_of(__import__("pandas").Timestamp("2016-03-31")) == "FY2015-16"


def test_simulate_with_tax_pays_less_reinvests_less():
    """Zero rates = identical to no tax; real rates log each financial year, pay tax, end lower."""
    from backtest import Cfg, month_ends
    from stoploss_backtest import simulate
    from tax import TaxCfg
    px, to, _ = _market_inputs()                                          # 2023-01-02 .. early 2024
    cfg = Cfg(lookback=20, cost_bps=20)
    reb = list(month_ends(px.index))
    r0, _, _ = simulate(px, px, px, to, cfg, 0.0, reb)
    rz, _, tdz = simulate(px, px, px, to, cfg, 0.0, reb, tax=TaxCfg(stcg_rate=0, ltcg_rate=0, cess=0))
    assert abs((1 + r0).prod() - (1 + rz).prod()) < 1e-12 and tdz.attrs["tax_paid"] == 0
    rt, _, tdt = simulate(px, px, px, to, cfg, 0.0, reb, tax=TaxCfg())
    log = tdt.attrs["tax_log"]
    assert list(log["fy"]) == ["FY2022-23", "FY2023-24 (to date)"]
    paid = tdt.attrs["tax_paid"]
    assert paid == log["tax"].sum() * 1e7 / TaxCfg().capital_inr
    assert (paid > 0) == ((1 + rt).prod() < (1 + r0).prod() - 1e-12)

def test_exits_only_never_trims_winners_and_reinvests_exit_cash_in_new_entries():
    """reinvest='exits_only': continuing holdings keep their share count; only entrants are bought, with all the cash."""
    import numpy as np
    import stoploss_backtest as sb
    from backtest import Cfg, month_ends
    from tax import TaxCfg
    px, to, _ = _market_inputs()
    cfg = Cfg(lookback=20, cost_bps=20)
    reb = list(month_ends(px.index))
    seen = []                                       # (date, shares dict, cash) after each review, via a probe
    orig = sb.bt.select_holdings

    def probe(held, ranked, top_n, buffer):
        out = orig(held, ranked, top_n, buffer)
        seen.append((set(held), list(out)))
        return out
    sb.bt.select_holdings = probe
    try:
        ret, turn, td = sb.simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only")
        r_eq, turn_eq, _ = sb.simulate(px, px, px, to, cfg, 0.0, reb)
    finally:
        sb.bt.select_holdings = orig
    # turnover on a review day = exits sold + entrants bought; with no exits it must be zero (no resizing)
    reviews = [d for d in reb if d in turn.index]
    k = 0
    for d in reviews:
        held, new = seen[k] if k < len(seen) else (set(), [])
        k += 1
        if held and set(new) == held:
            assert turn.loc[d] < 1e-12                # nothing changed -> nothing traded
    assert turn.sum() < turn_eq.sum()               # far less trading than the equal-weight reset
    assert abs(turn.iloc[0] - 1.0) < 1e-3           # first review invests all the cash
    _, _, tdt = sb.simulate(px, px, px, to, cfg, 0.0, reb, tax=TaxCfg(), reinvest="exits_only")
    assert np.isfinite(tdt.attrs["tax_paid"])


def test_tradingview_volatility_matches_hand_calculation():
    """tv_month = mean of (high-low)/|low|*100 over the bars in the last 30 calendar days (TradingView screener)."""
    import numpy as np
    import pandas as pd
    from backtest import Cfg, signals, tv_volatility
    days = pd.bdate_range("2024-01-01", periods=60)
    low = pd.DataFrame({"A": np.linspace(100, 160, 60)}, index=days)
    high = low * (1 + np.r_[np.full(30, 0.02), np.full(30, 0.05)])[:, None]   # range 2% then 5% of the low
    v = tv_volatility(high, low, 30)
    d = days[-1]
    win = days[(days > d - pd.Timedelta(days=30)) & (days <= d)]
    expect = ((high - low) / low * 100).loc[win, "A"].mean()
    assert abs(v.loc[d, "A"] - expect) < 1e-9 and abs(v.loc[d, "A"] - 5.0) < 1e-9   # last 30 days all 5%
    assert len(win) in (21, 22)                                            # ~21 trading days in 30 calendar days
    px = low * 1.01
    to = pd.DataFrame(1e8, index=days, columns=["A"])
    try:
        signals(px, to, Cfg(max_vol_pctile=0.9, vol_freq="tv_month"))
        raise AssertionError("tv_month without high/low must fail")
    except ValueError:
        pass
    *_, vol = signals(px, to, Cfg(max_vol_pctile=0.9, vol_freq="tv_month"), high, low)
    assert abs(vol.loc[d, "A"] - 5.0) < 1e-9


def test_ranking_addons_match_hand_calculation():
    """Plain ROC unchanged; risk-adjusted = ROC / 252d vol; smoothness and 52-week-high components by hand;
    blended score = mean of clipped cross-sectional z-scores."""
    import numpy as np
    import pandas as pd
    from backtest import Cfg, ranking_score, zscore
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2020-01-01", periods=400)
    px = pd.DataFrame(100 * np.exp(rng.normal(0.0005, 0.02, (400, 30)).cumsum(0)), index=days,
                      columns=[f"S{i}" for i in range(30)])
    d = days[-1]
    plain = ranking_score(px, Cfg(lookback=252))
    assert abs(plain.at[d, "S0"] - (px.at[d, "S0"] / px["S0"].iloc[-253] - 1)) < 1e-12
    skip = ranking_score(px, Cfg(lookback=252, skip=21))
    assert abs(skip.at[d, "S0"] - (px["S0"].iloc[-22] / px["S0"].iloc[-253] - 1)) < 1e-12
    ra = ranking_score(px, Cfg(lookback=252, risk_adjusted=True))
    vol = px["S0"].pct_change().iloc[-252:].std() * np.sqrt(252)
    assert abs(ra.at[d, "S0"] - plain.at[d, "S0"] / vol) < 1e-9
    r = px["S1"].pct_change().iloc[-252:]
    smooth = np.sign(plain.at[d, "S1"]) * ((r > 0).mean() - (r < 0).mean())
    near = px.at[d, "S1"] / px["S1"].iloc[-252:].max()
    both = ranking_score(px, Cfg(lookback=252, smoothness=True, near_high=True))
    up = (px.pct_change().iloc[-252:] > 0).mean() - (px.pct_change().iloc[-252:] < 0).mean()
    sm_all = np.sign(plain.loc[d]) * up
    nh_all = px.loc[d] / px.iloc[-252:].max()
    z = lambda x: ((x - x.mean()) / x.std()).clip(-3, 3)
    expect = (z(plain.loc[d]) + z(sm_all) + z(nh_all)) / 3
    assert abs(sm_all["S1"] - smooth) < 1e-12 and abs(nh_all["S1"] - near) < 1e-12
    assert np.allclose(both.loc[d], expect)
    blend = ranking_score(px, Cfg(lookbacks="126,252"))
    roc6 = px.loc[d] / px.iloc[-127] - 1
    assert np.allclose(blend.loc[d], (z(roc6) + z(plain.loc[d])) / 2)
    assert zscore(px).abs().max().max() <= 3


def test_liquid_fund_skims_each_10pct_and_refills_on_drawdowns():
    """Prices rise 80%, fall 35%, rise again: skims fire at each +10% ladder step (10% of the profit since the
    last level), refill 1 = half the liquid balance at -10% from the peak, refill 2 = the rest at -20%; money moved
    in and out is not counted as profit (NAV), and liquid=None is unchanged."""
    import numpy as np
    import pandas as pd
    from backtest import Cfg, month_ends
    from stoploss_backtest import LiquidCfg, simulate
    days = pd.bdate_range("2023-01-02", periods=360)
    path = np.r_[np.linspace(0, np.log(1.8), 120), np.linspace(np.log(1.8), np.log(1.8 * 0.65), 80),
                 np.linspace(np.log(1.8 * 0.65), np.log(1.8 * 0.65 * 1.5), 160)]
    syms = [f"L{i:02d}" for i in range(60)]
    px = pd.DataFrame(100 * np.exp(path[:, None] * (1 + np.arange(60)[None, :] / 600)), index=days, columns=syms)
    to = pd.DataFrame(1e8, index=days, columns=syms)
    cfg = Cfg(lookback=20, cost_bps=0, cash_rate=0.0)
    reb = list(month_ends(days))
    base, _, _ = simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only")
    same, _, _ = simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only", liquid=None)
    assert base.equals(same)
    r, _, td = simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only", liquid=LiquidCfg())
    log, bal = td.attrs["liquid_log"], td.attrs["liquid_balance"]
    due = log[log.event == "skim due"]
    assert len(due) >= 3
    level = due["note"].str.extract(r"since level ([0-9.]+)")[0].astype(float)
    assert (due["nav"] >= level * 1.1 - 1e-4).all()                                  # each skim >= +10% above its level
    paid = log[log.event.str.startswith("skim paid")]
    assert np.allclose(paid["amount"].values, due["amount"].values)
    refills = log[log.event.str.startswith("refill")]
    assert len(refills) == 2 and (refills["drawdown_pct"].iloc[0] <= -10) and (refills["drawdown_pct"].iloc[1] <= -20)
    d1, d2 = (pd.Timestamp(x) for x in refills["date"])
    before1 = bal.loc[:d1].iloc[-2]                                                 # balance the day before
    assert abs(refills["amount"].iloc[0] - 0.5 * before1) < 1e-12                   # half at -10%
    assert abs(bal.loc[d2]) < 1e-12                                                 # the rest at -20%: fund empty
    assert abs(bal.loc[d1] - 0.5 * before1) < 1e-12
    assert abs((1 + r).prod() - (1 + base).prod()) < 0.2                            # still the same strategy
    # skim_from_low (default): after the fall, profit booking restarts at +10% from the low, below the old high
    old_high = due[pd.to_datetime(due["date"]) < d1]["nav"].max()
    after = due[pd.to_datetime(due["date"]) > d2]
    assert len(after) >= 1 and after["nav"].iloc[0] < old_high
    _, _, td_old = simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only",
                            liquid=LiquidCfg(skim_from_low=False))
    lo = td_old.attrs["liquid_log"]
    assert not (lo[pd.to_datetime(lo["date"]) > d2]["event"] == "skim due").any()     # old rule: waits for a new high
    # refills are measured from where profit was last booked (dd_from="last_skim", default), not from the peak
    for _, rf in refills.iterrows():
        booked = due[pd.to_datetime(due["date"]) <= pd.Timestamp(rf["date"])]["nav"].iloc[-1]
        assert abs(rf["drawdown_pct"] - (rf["nav"] / booked - 1) * 100) < 1e-9
    assert refills["nav"].iloc[0] <= 0.9 * due[pd.to_datetime(due["date"]) <= d1]["nav"].iloc[-1] + 1e-12
    _, _, td_pk = simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only", liquid=LiquidCfg(dd_from="peak"))
    pk = td_pk.attrs["liquid_log"]
    pk_ref = pk[pk.event.str.startswith("refill")]
    assert len(pk_ref) >= 1 and (pk_ref["drawdown_pct"] <= -10).all()


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
