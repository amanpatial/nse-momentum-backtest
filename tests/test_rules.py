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
    held = {"V0", "V3"}
    sold = ranked_eligible(d, sig, adtv, px, vol, Cfg(max_vol_pctile=0.8), held)
    assert "V0" not in sold                                 # default: a volatile holding is dropped (sold)
    kept = ranked_eligible(d, sig, adtv, px, vol, Cfg(max_vol_pctile=0.8, vol_exit=False), held)
    assert list(kept.index) == [s for s in syms if s != "V8"]   # holding V0 stays (rank 1); V8 not held, still out
    adtv_low = adtv.copy()
    adtv_low["V0"] = 0.1
    assert "V0" not in ranked_eligible(d, sig, adtv_low, px, vol, Cfg(max_vol_pctile=0.8, vol_exit=False), held)
    # other filters (liquidity) still apply to holdings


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

    def probe(held, ranked, top_n, buffer, entry_ok=None):
        out = orig(held, ranked, top_n, buffer, entry_ok)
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


def test_capital_infusion_on_nifty_falls_from_peak():
    """Nifty rises to a peak, falls 25%, makes a new high, then falls 8%: each tier (-5/-10/-15/-20%) adds its % of the
    portfolio once per peak, at reviews only; tiers skipped between reviews are added together; a new peak re-arms
    them. Returns stay time-weighted (zero cost, equal-weight reset: identical to no infusion), money grows by the adds."""
    import numpy as np
    import pandas as pd
    from backtest import Cfg, month_ends
    from stoploss_backtest import InfuseCfg, simulate, xirr
    days = pd.bdate_range("2023-01-02", periods=380)
    syms = [f"S{i:02d}" for i in range(40)]
    rng = np.random.default_rng(3)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, (380, 40)), axis=0)), index=days, columns=syms)
    to = pd.DataFrame(1e8, index=days, columns=syms)
    nifty = pd.Series(np.r_[np.linspace(100, 120, 100), np.linspace(120, 90, 100), np.linspace(90, 130, 80),
                            np.linspace(130, 119.6, 100)], index=days)
    cfg = Cfg(lookback=20, cost_bps=0, cash_rate=0.0, start="2023-01-02")
    reb = list(month_ends(days))
    base, _, _ = simulate(px, px, px, to, cfg, 0.0, reb)
    same, _, _ = simulate(px, px, px, to, cfg, 0.0, reb, infuse=None)
    assert base.equals(same)
    r, _, td = simulate(px, px, px, to, cfg, 0.0, reb, infuse=InfuseCfg(peak_from="start"), infuse_index=nifty)
    log = td.attrs["infuse_log"]
    assert set(pd.to_datetime(log["date"])) <= set(reb)                               # reviews only
    first_fall = log[pd.to_datetime(log["date"]) < days[200]]
    assert first_fall["added_pct"].sum() == 17.5                                      # 2.5 + 5 + 5 + 5, once each
    tiers = ", ".join(first_fall["tiers"]).split(", ")
    assert sorted(tiers) == ["-10%", "-15%", "-20%", "-5%"]
    assert (first_fall["fall_pct"] >= first_fall["tiers"].str.split(", ").str[-1].str[1:-1].astype(float)).all()
    assert np.allclose(log["amount"], log["added_pct"] / 100 * log["portfolio_before"])
    second = log[pd.to_datetime(log["date"]) > days[280]]                             # new peak 130 re-armed the tiers
    assert second["added_pct"].sum() == 2.5 and (second["peak"] == 130).all()
    assert np.allclose(r.values, base.reindex(r.index).values, atol=1e-12)            # time-weighted: unchanged
    money = td.attrs["infuse_money"]
    assert abs(money.iloc[-1] - (1 + base).prod() * 1) > 0.05                         # more money at the end
    assert abs(td.attrs["infuse_total"] - log["amount"].sum()) < 1e-12
    # exits only: the new money is spread over all holdings, no cash left idle
    _, _, td_x = simulate(px, px, px, to, cfg, 0.0, reb, reinvest="exits_only",
                          infuse=InfuseCfg(peak_from="start"), infuse_index=nifty)
    assert len(td_x.attrs["infuse_log"]) == len(log)
    # xirr: 1 in, 1.1 out a year later = 10%
    assert abs(xirr([(pd.Timestamp("2020-01-01"), -1.0), (pd.Timestamp("2020-12-31"), 1.1)]) - 0.1) < 1e-3


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)


def test_volume_filter_applies_to_new_entries_only():
    """entry_ok limits new buys; holdings within the buffer are kept even if they fail it; empty slots stay empty."""
    ranked = [f"S{i}" for i in range(1, 41)]
    held = {"S2", "S25"}                                    # S25 fails the filter but is held within rank 30
    ok = {"S1", "S5", "S35"}
    out = select_holdings(held, ranked, 5, 30, ok)
    assert out == ["S2", "S25", "S1", "S5", "S35"]          # S35 (rank 35) allowed: no rank cap here
    assert select_holdings(held, ranked, 5, 30, {"S1"}) == ["S2", "S25", "S1"]   # nothing else qualifies


def test_volume_ratio_and_entry_allowed():
    import numpy as np
    import pandas as pd
    from backtest import Cfg, entry_allowed, volume_ratio
    idx = pd.bdate_range("2024-01-01", periods=80)
    vol = pd.DataFrame({"A": [100.0] * 60 + [200.0] * 20, "B": [100.0] * 80, "C": [np.nan] * 80}, index=idx)
    cfg = Cfg(vr_min=1.2)
    vr = volume_ratio(vol, cfg)
    d = idx[-1]
    assert abs(vr.loc[d, "A"] - 200 / ((40 * 100 + 20 * 200) / 60)) < 1e-12   # 20D avg / 60D avg (incl. last 20)
    assert vr.loc[d, "B"] == 1.0 and np.isnan(vr.loc[d, "C"])
    ranked = pd.Series([3.0, 2.0, 1.0], index=["B", "C", "A"])
    assert entry_allowed(d, ranked, vr, cfg) == {"A"}                    # 1.5 > 1.2; B = 1.0 fails; C no data
    assert entry_allowed(d, ranked, vr, Cfg(vr_min=1.2, vr_max_rank=2)) == set()   # A ranks 3rd
    assert entry_allowed(d, ranked, vr, Cfg()) is None                    # filter off


def test_put_hedge_pricing_expiries_and_sizing():
    """Black-Scholes put vs a hand value, quarterly expiry dates, budget-capped cover and the expiry payout."""
    import pandas as pd
    from hedge import HedgeCfg, PutHedge, bs_put, quarterly_expiries
    # r = q = 0, S = K = 100, sigma = 20%, T = 1: ATM put = 100 * (2 N(0.1) - 1) = 7.9656
    assert abs(bs_put(100, 100, 1.0, 0.2, 0.0, 0.0) - 7.9656) < 1e-3
    assert bs_put(100, 90, 0.0, 0.2, 0.0, 0.0) == 0.0 and bs_put(80, 90, 0.0, 0.2, 0.0, 0.0) == 10.0
    days = pd.bdate_range("2020-01-01", "2025-12-31")
    exp = quarterly_expiries(days)
    assert pd.Timestamp("2020-03-26") in exp                 # last Thursday of Mar 2020
    assert pd.Timestamp("2025-12-30") in exp                 # last Tuesday of Dec 2025 (after the switch)
    assert len(exp) == 24
    idx = pd.Series(10000.0, index=days)
    vix = pd.Series(15.0, index=days)
    h = PutHedge(HedgeCfg(budget=0.005, otm=0.05, skew=0.02), idx, vix, days)
    d = pd.Timestamp("2020-03-26")
    h.bought_any = True
    prem = h.buy(d, 1.0, 0.9)                                # portfolio 1.0, 0.9 invested; 17% vol -> ~1% put
    assert abs(prem - 0.005) < 1e-12                         # full cover costs more than 0.5%: capped
    assert 0 < h.units * 10000 < 0.9                         # so only part of the invested value is hedged
    assert h.K == 9500 and h.expiry == pd.Timestamp("2020-06-25")
    units = h.units
    assert h.settle(h.expiry - pd.Timedelta(days=1)) == 0.0  # not expired yet
    h.S[h.expiry] = 8000.0                                   # Nifty 8000 at expiry: payout = units x 1500
    assert abs(h.settle(h.expiry) - units * 1500) < 1e-12 and h.units == 0
    cheap = PutHedge(HedgeCfg(budget=0.05), idx, vix, days)  # 5% budget: full cover affordable
    cheap.bought_any = True
    p2 = cheap.buy(d, 1.0, 0.9)
    assert abs(cheap.units * 10000 - 0.9) < 1e-12 and p2 < 0.05


def test_chandelier_weekly_line_ratchet_and_exit_signal():
    """Weekly bars from daily data; line = highest close(n) - mult x Wilder ATR(n), ratcheted up; exit = close < prev line."""
    import numpy as np
    import pandas as pd
    from chandelier import ChandelierCfg, chandelier, weekly_bars
    days = pd.bdate_range("2024-01-01", "2024-03-29")            # Mon .. Fri, 13 full weeks
    wk_close = [100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 100, 99]
    c = pd.Series(np.repeat(wk_close, 5), index=days, dtype=float)
    close = c.to_frame("A")
    high, low = close + 1, close - 1                             # each day's range = 2
    wh, wl, wc = weekly_bars(close, high, low)
    assert list(wc.index) == list(days[4::5])                   # dated on Fridays
    assert wc["A"].tolist() == wk_close and (wh["A"] - wl["A"]).eq(2).all()
    cfg = ChandelierCfg(period=3, mult=2.0)
    line, ex = chandelier(close, high, low, cfg)
    tr = pd.Series([2.0] + [max(2.0, abs(wh["A"].iloc[t] - wc["A"].iloc[t - 1]), abs(wl["A"].iloc[t] - wc["A"].iloc[t - 1]))
                            for t in range(1, 13)], index=wc.index)
    atr = tr.ewm(alpha=1 / 3, adjust=False, min_periods=3).mean()
    raw = wc["A"].rolling(3).max() - 2 * atr
    assert np.isnan(line["A"].iloc[1]) and abs(line["A"].iloc[2] - raw.iloc[2]) < 1e-9
    for t in range(3, 11):                                       # rising: line = max(raw, previous line)
        assert abs(line["A"].iloc[t] - max(raw.iloc[t], line["A"].iloc[t - 1])) < 1e-9
    assert not ex["A"].iloc[:11].any()
    assert ex["A"].iloc[11] and 100 < line["A"].iloc[10]          # drop to 100 closes below last week's line
    # a week whose last trading day is not a Friday at the end of the data is unfinished: no weekly close
    _, _, wc2 = weekly_bars(close.iloc[:-2], high.iloc[:-2], low.iloc[:-2])
    assert wc2.index[-1] == days[-6]


def test_chandelier_exit_ignores_rank_and_refills_at_reviews():
    """With ce: holdings are never sold for rank, only at a weekly Chandelier exit; empty slots are filled at reviews."""
    import numpy as np
    import pandas as pd
    import stoploss_backtest as sb
    from backtest import Cfg, month_ends
    from chandelier import ChandelierCfg, chandelier
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2020-01-01", "2023-12-29")
    syms = [f"S{i:02d}" for i in range(40)]
    drift = rng.normal(0.0004, 0.0012, len(syms))
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(drift, 0.02, (len(days), len(syms))), axis=0)),
                      index=days, columns=syms)
    to = pd.DataFrame(1e9, index=days, columns=syms)
    high, low = px * 1.01, px * 0.99
    cfg = Cfg(lookback=63, top_n=5, buffer=8, cost_bps=0, start="2020-06-01")
    reb = list(month_ends(days))
    ce = ChandelierCfg(period=10, mult=2.0)
    _, _, td = sb.simulate(px, px, low, to, cfg, 0.0, reb, high=high, ce=ce)
    _, _, td_rank = sb.simulate(px, px, low, to, cfg, 0.0, reb, high=high)
    reasons = set(td["exit_reason"].astype(str).str.replace(r"OPEN.*", "OPEN", regex=True))
    assert reasons <= {"chandelier exit", "OPEN"} and "chandelier exit" in reasons
    assert any(r.startswith("rank >") for r in td_rank["exit_reason"].astype(str))
    _, ex = chandelier(px, high, low, ce)
    for t in td[td["exit_reason"] == "chandelier exit"].itertuples():
        assert ex.at[pd.Timestamp(t.exit_rank_date), t.symbol]       # sold on a weekly exit signal, that close
    for t in td.itertuples():
        assert pd.Timestamp(t.ranking_date) in reb                    # every buy happens at a review
    held = td.groupby("ranking_date").size()
    assert held.iloc[0] == 5 and (held <= 5).all()


def test_chandelier_with_rank_exit_sells_on_either_rule():
    """ce.rank_exit: rank exits at reviews AND weekly Chandelier exits both happen; never more than top_n held."""
    import numpy as np
    import pandas as pd
    import stoploss_backtest as sb
    from backtest import Cfg, month_ends
    from chandelier import ChandelierCfg
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2020-01-01", "2023-12-29")
    syms = [f"S{i:02d}" for i in range(40)]
    drift = rng.normal(0.0004, 0.0012, len(syms))
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(drift, 0.02, (len(days), len(syms))), axis=0)),
                      index=days, columns=syms)
    to = pd.DataFrame(1e9, index=days, columns=syms)
    cfg = Cfg(lookback=63, top_n=5, buffer=8, cost_bps=0, start="2020-06-01")
    _, _, td = sb.simulate(px, px, px * 0.99, to, cfg, 0.0, list(month_ends(days)), high=px * 1.01,
                           ce=ChandelierCfg(period=10, mult=2.0, rank_exit=True))
    why = td["exit_reason"].astype(str)
    assert (why == "chandelier exit").any() and why.str.startswith("rank >").any()
    open_ = td[why.str.startswith("OPEN")]
    assert len(open_) <= 5


def test_rolling_returns_index_alignment_and_day_stats():
    """Rolling window = calendar months back from each day; index returns carried over missing days; hit rates."""
    import numpy as np
    import pandas as pd
    import rolling
    days = pd.bdate_range("2020-01-01", "2021-12-31")
    r = pd.DataFrame({"a": 0.001, "b": 0.0}, index=days)
    roll = rolling.rolling_returns(r, 12)
    assert roll.index[0] >= pd.Timestamp("2020-12-31")             # first full 12-month window
    d = pd.Timestamp("2021-06-15")
    n = ((days > d - pd.DateOffset(months=12)) & (days <= d)).sum()  # trading days in the window
    assert abs(roll.at[d, "a"] - ((1.001 ** n) - 1) * 100) < 1e-9 and roll["b"].eq(0).all()
    close = pd.Series([100.0, 110.0, 99.0], index=pd.to_datetime(["2019-12-31", "2020-01-01", "2020-01-03"]))
    ir = rolling.index_returns(days[:4], close)                       # 2 Jan has no quote, 6 Jan neither
    assert np.allclose(ir.values, [0.10, 0.0, -0.10, 0.0])
    ds = rolling.day_stats(pd.Series([0.01, -0.01, 0.0, 0.02]), pd.Series([0.0, 0.0, 0.0, 0.01]))
    assert ds["days_ahead_%"] == 50 and ds["days_behind_%"] == 25 and abs(ds["avg_gap_ahead_pts"] - 1.0) < 1e-9
    summ = rolling.summary(r, roll, "b")
    assert summ.at["a", "windows_ahead_%"] == 100 and summ.at["a", "days_ahead_%"] == 100
    yv = rolling.yearly_vs(r, roll, "a", "b")
    assert list(yv.index) == [2020, 2021] and yv.at[2021, "Days ahead %"] == 100


def test_quarterly_hedge_check_pays_fall_beyond_strike():
    """Calendar-quarter check: a 20% Nifty fall with a 5%-below strike pays 15% of the hedged value; part quarters
    at the ends are skipped; the hedged portfolio compounds payout minus premium."""
    import pandas as pd
    from hedge import check_summary, quarterly_check
    days = pd.bdate_range("2019-10-01", "2020-09-30")
    nifty = pd.Series(100.0, index=pd.bdate_range("2019-06-01", "2020-09-30"))
    nifty[(nifty.index >= "2020-03-31") & (nifty.index < "2020-04-01")] = 80.0    # Q1 ends 20% lower
    nifty[nifty.index >= "2020-04-01"] = 80.0
    port = pd.Series(0.0, index=days)
    q = quarterly_check(nifty, None, port, otm=0.05, cover=0.5, skew=0.02)
    assert list(q["quarter"]) == ["2019Q4", "2020Q1", "2020Q2", "2020Q3"]
    q1 = q.set_index("quarter").loc["2020Q1"]
    assert abs(q1["beyond_strike_pct"] - 15.0) < 1e-9
    assert abs(q1["payout"] - q1["value_start"] * 0.5 * 0.15) < 1e-12
    assert (q.set_index("quarter").drop("2020Q1")["payout"] == 0).all()
    assert (q["premium"] > 0).all()
    s = check_summary(q)
    assert abs(s["final_hedged"] - q["value_hedged"].iloc[-1]) < 1e-12 and s["final_no_hedge"] == 1.0
    assert abs(s["net"] - (s["payout"] - s["premium"])) < 1e-12


def test_ema_exit_signal_and_engine_sells_at_first_close_below():
    """Daily EMA exit: the signal is close < that day's EMA (TradingView ema(), alpha = 2 / (n + 1)); in the engine a
    holding is sold at the first such close, logged with its EMA, and the slot stays empty until the next review."""
    import numpy as np
    import pandas as pd
    import backtest as bt
    from ema_exit import EmaExitCfg, ema_exit
    from stoploss_backtest import simulate
    s = pd.DataFrame({"A": [10.0, 11, 12, 13, 12.0]})
    ema, ex = ema_exit(s, EmaExitCfg(span=3))
    a, e = 0.5, [10.0]
    for v in s["A"][1:]:
        e.append(a * v + (1 - a) * e[-1])
    assert np.isnan(ema["A"][1]) and np.allclose(ema["A"][2:], e[2:])
    assert list(ex["A"]) == [False, False, False, False, True]           # 12.0 < EMA 12.0625

    dates = pd.bdate_range("2021-01-01", "2021-04-30")
    syms = [f"S{i}" for i in range(6)]
    close = pd.DataFrame({x: 100 * (1.001 + i / 1000) ** np.arange(len(dates)) for i, x in enumerate(syms)},
                         index=dates)
    drop_day = dates[dates > "2021-02-10"][0]
    close.loc[drop_day:, "S5"] = close.loc[drop_day:, "S5"] * 0.9           # S5 (the top stock) falls 10% once
    to = close * 0 + 1e9
    cfg = bt.Cfg(lookback=5, top_n=2, buffer=3, start="2021-01-01", min_adtv_cr=0.0, cost_bps=0.0)
    ret, turn, td = simulate(close, close, close, to, cfg, 0.0, ce=EmaExitCfg(span=5))
    ema5, _ = ema_exit(close, EmaExitCfg(span=5))
    ex = td[td["exit_reason"] == "close < EMA 5"]
    assert len(ex) >= 1
    t = ex.iloc[0]
    assert t["symbol"] == "S5" and pd.Timestamp(t["exit_rank_date"]) == drop_day
    assert abs(t["ema_line"] - ema5.at[drop_day, "S5"]) < 0.01
    rebought = td[(td["symbol"] != "S5") & (pd.to_datetime(td["ranking_date"]) > drop_day)]
    assert (pd.to_datetime(rebought["ranking_date"]).dt.is_month_end
            | (pd.to_datetime(rebought["ranking_date"]) == pd.to_datetime(rebought["ranking_date"]) + pd.offsets.BMonthEnd(0))).all()


def test_ema_exit_refill_buys_next_ranked_stock_at_next_close():
    """EMA exit with refill: the day after an exit, the best-ranked stock not held (above its EMA) is bought at the
    close with the exited slot's cash; without refill the slot waits for the month-end review."""
    import numpy as np
    import pandas as pd
    import backtest as bt
    from ema_exit import EmaExitCfg
    from stoploss_backtest import simulate
    dates = pd.bdate_range("2021-01-01", "2021-04-30")
    syms = [f"S{i}" for i in range(6)]
    close = pd.DataFrame({x: 100 * (1.001 + i / 1000) ** np.arange(len(dates)) for i, x in enumerate(syms)},
                         index=dates)
    drop_day = dates[dates > "2021-02-10"][0]
    close.loc[drop_day:, "S5"] = close.loc[drop_day:, "S5"] * 0.9
    to = close * 0 + 1e9
    cfg = bt.Cfg(lookback=5, top_n=2, buffer=3, start="2021-01-01", min_adtv_cr=0.0, cost_bps=0.0)
    next_day = dates[dates.get_loc(drop_day) + 1]
    _, _, td = simulate(close, close, close, to, cfg, 0.0, ce=EmaExitCfg(span=5, refill=True))
    new = td[pd.to_datetime(td["ranking_date"]) == next_day]
    assert list(new["symbol"]) == ["S3"]                                   # S5 out, S4 held: next best is S3
    held = td[(pd.to_datetime(td["ranking_date"]) <= next_day)
              & ((td["exit_rank_date"].isna()) | (pd.to_datetime(td["exit_rank_date"]) > next_day))]
    assert len(held) == 2                                                  # back to top_n the day after the exit
    _, _, td0 = simulate(close, close, close, to, cfg, 0.0, ce=EmaExitCfg(span=5))
    assert not (pd.to_datetime(td0["ranking_date"]) == next_day).any()    # default: waits for month-end


def test_profit_spread_reinvestment_splits_net_profit_across_all_holdings():
    """profit_spread: an exit's capital goes to the new entrant; its net profit is split equally across ALL holdings
    (entrant included). exits_only gives the entrant everything. With no costs, equity is the same on the review."""
    import numpy as np
    import pandas as pd
    import backtest as bt
    from stoploss_backtest import simulate
    dates = pd.bdate_range("2021-01-01", "2021-03-31")
    t = np.arange(len(dates))
    a = np.where(dates <= "2021-02-15", 1.01 ** t, 1.01 ** (dates <= "2021-02-15").sum())        # rises, then flat
    c = np.where(dates <= "2021-02-19", 1.0, 1.03 ** np.maximum(t - (dates <= "2021-02-19").sum() + 1, 0))
    close = pd.DataFrame({"A": 100 * a, "B": 100 * 1.005 ** t, "C": 100 * c, "D": 100 * 1.0001 ** t}, index=dates)
    to = close * 0 + 1e9
    cfg = bt.Cfg(lookback=5, top_n=2, buffer=2, start="2021-01-01", min_adtv_cr=0.0, cost_bps=0.0)
    r_s, _, td_s = simulate(close, close, close, to, cfg, 0.0, reinvest="profit_spread")
    r_e, _, td_e = simulate(close, close, close, to, cfg, 0.0, reinvest="exits_only")
    feb = pd.Timestamp("2021-02-26")
    a_exit = td_s[(td_s["symbol"] == "A") & (pd.to_datetime(td_s["exit_rank_date"]) == feb)]
    assert len(a_exit) == 1
    profit = 0.5 * close.at[feb, "A"] / close.at[pd.Timestamp("2021-01-29"), "A"] - 0.5
    assert profit > 0
    log = td_s.attrs["spread_log"].set_index("date").loc[feb.date()]
    assert abs(log["net_pnl"] - profit) < 1e-9 and abs(log["spread"] - profit) < 1e-9
    assert log["holdings"] == 2 and abs(log["per_holding"] - profit / 2) < 1e-9
    c_s = td_s[(td_s["symbol"] == "C") & (pd.to_datetime(td_s["ranking_date"]) == feb)].iloc[0]
    c_e = td_e[(td_e["symbol"] == "C") & (pd.to_datetime(td_e["ranking_date"]) == feb)].iloc[0]
    assert abs(c_s["invested"] - 0.5) < 1e-9                         # capital only (its profit share is a top-up)
    assert abs(c_e["invested"] - (0.5 + profit)) < 1e-9              # exits_only: everything to the entrant
    eq_s, eq_e = (1 + r_s).cumprod(), (1 + r_e).cumprod()
    assert abs(eq_s[feb] - eq_e[feb]) < 1e-12                        # same money, split differently


def test_ema_exit_entry_needs_close_above_an_existing_ema():
    """EMA rule entries: a stock is bought only when its close is at or above its EMA, and never before it has enough
    history for the EMA to exist (e.g. 200 days for EMA 200)."""
    import numpy as np
    import pandas as pd
    import backtest as bt
    from ema_exit import EmaExitCfg, ema_entry_block, ema_exit
    from stoploss_backtest import simulate
    c = pd.DataFrame({"A": [10.0, 11, 12, 13, 12.0], "B": [np.nan, np.nan, 5.0, 6.0, 7.0]})
    ema, _ = ema_exit(c, EmaExitCfg(span=3))
    blk = ema_entry_block(c, ema)
    assert list(blk["A"]) == [True, True, False, False, True]          # no EMA yet, then above, then below
    assert list(blk["B"]) == [True, True, True, True, False]           # B's EMA needs 3 closes: day 5

    dates = pd.bdate_range("2021-01-01", "2021-06-30")
    syms = [f"S{i}" for i in range(6)]
    close = pd.DataFrame({x: 100 * (1.001 + i / 1000) ** np.arange(len(dates)) for i, x in enumerate(syms)},
                         index=dates)
    close.loc[: dates[59], "S5"] = np.nan                               # S5 (fastest riser) lists on day 61
    to = close * 0 + 1e9
    cfg = bt.Cfg(lookback=5, top_n=2, buffer=2, start="2021-01-01", min_adtv_cr=0.0, cost_bps=0.0)
    _, _, td0 = simulate(close, close, close, to, cfg, 0.0)                    # rank only: S5 bought end-April
    assert pd.Timestamp(td0[td0["symbol"] == "S5"]["buy_date"].iloc[0]) < dates[60 + 49]
    _, _, td = simulate(close, close, close, to, cfg, 0.0, ce=EmaExitCfg(span=50, rank_exit=True))
    s5 = td[td["symbol"] == "S5"]
    assert len(s5) and (pd.to_datetime(s5["buy_date"]) >= dates[60 + 49]).all()   # only once EMA 50 exists


def test_sip_monthly_instalments_step_up_and_money_value():
    """Monthly SIP: one instalment at every month-end after the start, 12 at the first amount and then step_up more;
    the money is invested (cash stays near zero) and returns stay time-weighted (prices flat -> no return)."""
    import numpy as np
    import pandas as pd
    import backtest as bt
    from stoploss_backtest import SipCfg, simulate
    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    syms = [f"S{i}" for i in range(6)]
    close = pd.DataFrame({x: 100 * (1.0005 + i / 2000) ** np.arange(len(dates)) for i, x in enumerate(syms)},
                         index=dates)
    to = close * 0 + 1e9
    cfg = bt.Cfg(lookback=5, top_n=3, buffer=4, start="2020-02-03", min_adtv_cr=0.0, cost_bps=0.0)
    for reinvest, review in (("equal_weight", 0), ("exits_only", 0), ("exits_only", 91)):
        c = bt.Cfg(**{**cfg.__dict__, "review_days": review})
        ret, _, td = simulate(close, close, close, to, c, 0.0, reinvest=reinvest, sip=SipCfg(amount=0.01, step_up=0.1))
        log = td.attrs["sip_log"]
        assert len(log) == 23                                           # start 3 Feb 2020: Feb 2020 .. Dec 2021
        pre = td.attrs["infuse_money"].loc[:"2020-02-02"]                   # money before the start date, if any
        a0 = 0.01 * (pre.iloc[-1] if len(pre) else 1.0)                    # 1% of the money at the start date
        assert np.allclose(log["amount"][:12], a0) and np.allclose(log["amount"][12:], a0 * 1.1)
        assert pd.Timestamp(log["date"].iloc[0]) == pd.Timestamp("2020-02-28")   # first month-end after the start
        money = td.attrs["infuse_money"]
        growth = (1 + ret.loc[money.index]).prod()
        # money at the end = time-weighted growth of the start + each instalment's growth since it arrived
        part = sum(a * (1 + ret.loc[pd.Timestamp(dd):]).iloc[1:].prod() for dd, a in zip(log["date"], log["amount"]))
        assert abs(money.iloc[-1] - (money.iloc[0] / (1 + ret.iloc[0]) * growth + part)) < 1e-6, reinvest
    assert "sip_log" not in simulate(close, close, close, to, cfg, 0.0)[2].attrs
