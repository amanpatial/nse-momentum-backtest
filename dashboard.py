"""Interactive dashboard for the momentum backtest results.

Usage: streamlit run dashboard.py      (after ./run_all.sh has written results/)

Pages: Overview, Trades, Experiments (reads results/), and Run a backtest (reruns backtest.run on
data/smallcap.duckdb with your own settings). The command-line scripts are unchanged.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import index_compare as ic
import ingest
import paths

# Datasets the dashboard can show; the sidebar picks one and sets RES / DB / DATASET below.
DATASETS = {
    "Main · 2021–2026 (IITKGP)": dict(res=paths.RESULTS_DIR, db=paths.DB, cmd="./run_all.sh", note=None),
    "10 years · 2017–2026 (Yahoo)": dict(
        res=paths.RESULTS_10Y_DIR, db=paths.DB_10Y, cmd="DATASET=10y ./run_all.sh",
        note="Uses today's Nifty 500 list over 10 years, so survivorship bias is larger: on the stocks both "
             "datasets share, returns are about 8 points a year lower (README, section 6.6)."),
    "2015 index list · 2015–2026 (point-in-time)": dict(
        res=paths.RESULTS_PIT2015_DIR, db=paths.DB_PIT2015, cmd="DATASET=pit2015 ./run_all.sh",
        note="The 500 companies in the Nifty 500 on 25 Mar 2015, followed to 2026 including later delistings, "
             "mergers and bankruptcies: no survivorship bias from today's list (README, section 6.9)."),
    "Nifty 250 · 2015–2026 (TradingView)": dict(
        res=paths.RESULTS_TV250_DIR, db=paths.DB_TV250, cmd="DATASET=nifty250tv ./run_all.sh",
        note="250 stocks from the 2015 Nifty 500 list, alphabetical A–M only (no Reliance, SBI, TCS...), with ~58 "
             "A–M names missing, many of them later delisted. See Experiments > Parameter grid (README, section 6.12)."),
    "Nifty 250 · 2005–2026 (TradingView, long history)": dict(
        res=paths.RESULTS_TV250_LONG_DIR, db=paths.DB_TV250_LONG, cmd="DATASET=nifty250tv_long ./run_all.sh",
        long_index=True, default_start="2005-01-01",
        note="Same 250 stocks with prices from 2004, for backtests from 2005. Strong look-ahead bias before 2015: the "
             "stocks were chosen because they were in the Nifty 500 in March 2015, i.e. companies that grew or survived "
             "from 2005 to 2015. Market filter: Nifty 50 data from 1990 (TradingView file in data/external), Nifty 500 from Sep 2005 (README, 6.15)."),
    **{f"World indices · USD · {label}": dict(
        res=paths.RESULTS_WORLD_DIR, db=paths.DB_WORLD_USD, cmd="python world_import.py", world=True,
        index_prefix=ingest.WORLD_USD_PREFIX, usd=True, default_start=start, min_start=start, end="2026-11-30",
        cost_bps=10.0, base=dict(top_n=5, buffer=8, min_adtv_cr=0.0),     # 48 indices: hold 5, sell below rank 8
        note=f"39 country indices in US DOLLARS (each index ÷ Yahoo's daily USD rate), {label}, ranked against "
             f"each other (Run a backtest and Rolling returns pages). {count} Some indices have no USD price before their exchange "
             "rate starts on Yahoo (Turkey from Jan 2005; Brazil has no rate Aug 2004–Mar 2006) or before their "
             "own data starts. 9 near-duplicate indices (e.g. Dow Jones, Nifty 500, 2nd/3rd Chinese and Malaysian) are left out (world_import.DUPLICATES). No volume, so the volume and liquidity filters are off. Price indices "
             "(no dividends) except the DAX.")
       for label, start, count in [
           ("Apr 2016 – Nov 2026", "2016-04-01", "37 indices are priced on 1 Apr 2016, all 39 from 2017."),
           ("Jan 2005 – Nov 2026", "2005-01-01", "29 indices are priced in Jan 2005, 32 by 2008, all 39 from 2017.")]},
    "World indices · local currency · 1995–2026": dict(
        res=paths.RESULTS_WORLD_DIR, db=paths.DB_WORLD, cmd="python world_import.py", world=True,
        index_prefix=ingest.WORLD_PREFIX, default_start="2006-01-01", min_start="1995-01-01", cost_bps=10.0,
        base=dict(top_n=5, buffer=8, min_adtv_cr=0.0),
        note="39 country indices in their LOCAL currency, no FX conversion: high-inflation markets (Argentina, "
             "Turkey, Pakistan) look much stronger than they were in dollars; prefer the USD datasets for "
             "cross-country ranking. Run a backtest and Rolling returns pages only. No volume, so the volume and liquidity filters are "
             "off. 16 indices in 1995, 30 in 2005, all 39 from 2017."),
}
DEFAULT_DATASET = "Nifty 250 · 2015–2026 (TradingView)"   # selected when the dashboard opens
RES, DB, DATASET = paths.RESULTS_TV250_DIR, paths.DB_TV250, DATASETS[DEFAULT_DATASET]   # set by the sidebar

st.set_page_config(page_title="NSE Momentum Backtest", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- theme & palette

def is_dark() -> bool:
    """True when the viewer's Streamlit theme is dark (falls back to light on older Streamlit)."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


DARK = is_dark()
# Validated categorical palette (fixed order, light / dark steps); see the dataviz reference palette.
SLOTS = (["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9"] if DARK else
         ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"])
INK = "#f0efec" if DARK else "#0b0b0b"
INK2 = "#c3c2b7" if DARK else "#52514e"
MUTED = "#898781"
GRID = "#2c2c2a" if DARK else "#e1e0d9"
AXIS = "#383835" if DARK else "#c3c2b7"
SURFACE = "#1a1a19" if DARK else "#fcfcfb"
GAIN, LOSS, MID = SLOTS[0], ("#e66767" if DARK else "#e34948"), ("#383835" if DARK else "#f0efec")
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# Colour follows the entity, on every page.
ENTITY = {"Strategy (net)": SLOTS[0], "Strategy (gross)": SLOTS[0], "Buy & hold": SLOTS[1],
          "Equal-weight benchmark": MUTED}
DASH = {"Strategy (gross)": "dot", "Equal-weight benchmark": "dash"}
RET_NAMES = {"net": "Strategy (net)", "gross": "Strategy (gross)", "buy_hold": "Buy & hold",
             "bench": "Equal-weight benchmark"}


def style(fig: go.Figure, height: int = 380, ytitle: str = "", yfmt: str | None = None,
          log: bool = False, hover: str = "x unified") -> go.Figure:
    """Apply the shared chart look: thin hairline grid, recessive axes, legend on top, unified hover."""
    fig.update_layout(
        height=height, margin=dict(l=70, r=20, t=40, b=40), hovermode=hover,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK2, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor=SURFACE, font_color=INK, bordercolor=AXIS),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont_color=MUTED, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, linecolor=AXIS, tickfont_color=MUTED,
                     zeroline=False, title_text=ytitle, title_font_color=MUTED, automargin=True,
                     type="log" if log else "-", tickformat=yfmt)
    return fig


def show(fig: go.Figure):
    """Render a Plotly figure full width with our own styling (not Streamlit's chart theme)."""
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


def data_view(df: pd.DataFrame, label: str = "Show data"):
    """Collapsible table under a chart (the accessible view of the same numbers)."""
    with st.expander(label):
        st.dataframe(df, width="stretch")


# ---------------------------------------------------------------- loading

@st.cache_data
def read_csv(path: str, mtime: float, **kw) -> pd.DataFrame:
    """Read a results CSV (full path + mtime are the cache key, so datasets and reruns never mix)."""
    return pd.read_csv(path, **kw)


def load(rel: str, **kw) -> pd.DataFrame | None:
    """Load <selected results dir>/<rel> if it exists, else None."""
    p = RES / rel
    return read_csv(str(p), p.stat().st_mtime, **kw) if p.exists() else None


def load_json(rel: str) -> dict | None:
    """Load <selected results dir>/<rel> JSON if it exists, else None."""
    p = RES / rel
    return json.loads(p.read_text()) if p.exists() else None


def need(*objs) -> bool:
    """Show a hint and return False if any required results file is missing."""
    if any(o is None for o in objs):
        st.warning(f"Some results are missing for this dataset. Run `{DATASET['cmd']}` in the repo root, then reload.")
        return False
    return True


def daily(rel: str) -> pd.DataFrame | None:
    """Daily returns CSV indexed by date."""
    df = load(rel, index_col=0, parse_dates=True)
    return None if df is None else df.sort_index()


def equity(r: pd.DataFrame) -> pd.DataFrame:
    """Value of Rs 1 cr over time from daily returns (NaN = not yet invested)."""
    return (1 + r.fillna(0.0)).cumprod().where(r.ffill().notna())


def drawdown(eq: pd.DataFrame) -> pd.DataFrame:
    """Drop from the running peak, as a fraction."""
    return eq / eq.cummax() - 1


# ---------------------------------------------------------------- shared charts

def growth_chart(eq: pd.DataFrame, colors: dict, dashes: dict | None = None, log: bool = False,
                 height: int = 420) -> go.Figure:
    """Growth of Rs 1 cr, one line per column; the final value is shown in the legend."""
    fig = go.Figure()
    for col in eq.columns:
        s = eq[col].dropna()
        fig.add_trace(go.Scatter(
            x=s.index, y=s, name=f"{col} · {s.iloc[-1]:.2f} cr", mode="lines",
            line=dict(color=colors.get(col, MUTED), width=2, dash=(dashes or {}).get(col, "solid")),
            hovertemplate="%{y:.2f} cr"))
    return style(fig, height, "Value of Rs 1 cr (crore)", log=log)


def drawdown_chart(dd: pd.DataFrame, colors: dict, height: int = 260) -> go.Figure:
    """Drawdown lines (0 = at a new high)."""
    fig = go.Figure()
    for col in dd.columns:
        s = dd[col].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s, name=f"{col} · worst {s.min():.1%}", mode="lines",
                                 line=dict(color=colors.get(col, MUTED), width=2),
                                 hovertemplate="%{y:.1%}"))
    return style(fig, height, "Drawdown", yfmt=".0%")


def monthly_heatmap(r: pd.Series) -> tuple[go.Figure, pd.DataFrame]:
    """Calendar heatmap of monthly returns (diverging: red loss, gray zero, blue gain)."""
    m = (1 + r.dropna()).groupby([r.dropna().index.year, r.dropna().index.month]).prod() - 1
    tbl = m.unstack()
    tbl.columns = [pd.Timestamp(2000, c, 1).strftime("%b") for c in tbl.columns]
    tbl["Year"] = (1 + tbl.fillna(0)).prod(axis=1) - 1
    z = tbl.drop(columns="Year")
    lim = float(np.nanmax(np.abs(z.values)))
    fig = go.Figure(go.Heatmap(
        z=z.values, x=z.columns, y=[str(y) for y in z.index], zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, LOSS], [0.5, MID], [1, GAIN]], xgap=2, ygap=2,
        text=np.where(np.isnan(z.values), "", np.vectorize(lambda v: f"{v:+.1%}")(np.nan_to_num(z.values))),
        texttemplate="%{text}", textfont=dict(size=11, color=INK),
        hovertemplate="%{x} %{y}: %{z:+.2%}<extra></extra>", colorbar=dict(tickformat=".0%", thickness=10)))
    style(fig, 60 + 34 * len(z), hover="closest")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", type="category")
    return fig, (tbl * 100).round(1)


def stat_tiles(s: dict, ref: dict | None, one_cr: float, ref_cr: float | None, turnover: float | None = None,
               ref_label: str = "buy & hold"):
    """Headline tiles; deltas compare with the reference (buy & hold by default)."""
    cols = st.columns(5 if turnover is not None else 4)
    d = (lambda k, f: f(s[k] - ref[k])) if ref else (lambda k, f: None)
    cols[0].metric("CAGR", f"{s['CAGR']:.1%}", d("CAGR", lambda v: f"{v * 100:+.1f} pts vs {ref_label}"))
    cols[1].metric("Sharpe (rf = 0)", f"{s['Sharpe(rf=0)']:.2f}", d("Sharpe(rf=0)", lambda v: f"{v:+.2f}"))
    cols[2].metric("Max drawdown", f"{s['MaxDD']:.1%}", d("MaxDD", lambda v: f"{v * 100:+.1f} pts"))
    cols[3].metric("Rs 1 cr becomes", f"{one_cr:.2f} cr",
                   f"{one_cr - ref_cr:+.2f} cr" if ref_cr is not None else None)
    if turnover is not None:
        cols[4].metric("Annual turnover", f"{turnover:.1f}x")


def exit_group(reason) -> str:
    """Exit reason with the numbers dropped, for counting: 'ineligible: illiquid (0.3 cr ...)' -> 'ineligible'."""
    r = str(reason)
    return ("still held" if r.startswith("OPEN") or r in ("nan", "None") else r.split(":")[0].strip()
            if r.startswith("ineligible") else "rank" if r.startswith("rank") else r)


def trade_section(trades: pd.DataFrame, ref: pd.DataFrame | None = None, ref_label: str = "",
                  start=None, label: str = "This strategy"):
    """Trade counts for a share-engine run: tiles (with deltas vs the reference run), exits by reason, buys a year."""
    def stats(td):
        td = td.copy()
        td["buy_date"], td["sell_date"] = pd.to_datetime(td["buy_date"]), pd.to_datetime(td["sell_date"])
        if start is not None:
            td = td[td["buy_date"] >= pd.Timestamp(start)]
        closed = td[td["sell_date"].notna()]
        yrs = max((td["buy_date"].max() - td["buy_date"].min()).days / 365.25, 1e-9) if len(td) else 1
        return td, closed, dict(n=len(td), closed=len(closed), open=len(td) - len(closed), per_year=len(td) / yrs,
                                win=(closed["net_pnl_pct"] > 0).mean() if len(closed) else float("nan"),
                                avg=closed["net_pnl_pct"].mean() if len(closed) else float("nan"),
                                days=closed["holding_days"].median() if len(closed) else float("nan"))
    td, closed, s = stats(trades)
    r = stats(ref)[2] if ref is not None and len(ref) else None
    dlt = (lambda k, f: f(s[k] - r[k]) + f" vs {ref_label}") if r else (lambda k, f: None)
    st.subheader("Trades")
    m = st.columns(6)
    m[0].metric("Total trades", f"{s['n']}", dlt("n", lambda v: f"{v:+.0f}"), delta_color="off")
    m[1].metric("Trades a year", f"{s['per_year']:.0f}", dlt("per_year", lambda v: f"{v:+.0f}"), delta_color="off")
    m[2].metric("Closed / still held", f"{s['closed']} / {s['open']}")
    m[3].metric("Win rate (closed)", f"{s['win']:.1%}", dlt("win", lambda v: f"{v * 100:+.1f} pts"),
                delta_color="off")
    m[4].metric("Average net P&L", f"{s['avg']:+.1f}%", dlt("avg", lambda v: f"{v:+.1f} pts"), delta_color="off")
    m[5].metric("Median holding", f"{s['days']:.0f} days", dlt("days", lambda v: f"{v:+.0f} days"),
                delta_color="off")
    c1, c2 = st.columns([2, 3])
    with c1:
        by = td.assign(exit=td["exit_reason"].map(exit_group))
        tab = by.groupby("exit").agg(trades=("symbol", "size"), avg_net_pnl_pct=("net_pnl_pct", "mean"),
                                     median_days=("holding_days", "median"))
        tab = tab.sort_values("trades", ascending=False).round(1).reset_index()
        st.caption("Trades by exit reason (P&L net of costs; still-held trades marked at the last close)")
        st.dataframe(tab, width="stretch", hide_index=True)
    with c2:
        yr = td["buy_date"].dt.year.value_counts().sort_index()
        fig = go.Figure(go.Bar(x=yr.index.astype(str), y=yr.values, marker_color=SLOTS[0], name=label,
                               hovertemplate="%{x}: %{y} buys<extra>" + label + "</extra>"))
        if ref is not None and len(ref):
            ry = stats(ref)[0]["buy_date"].dt.year.value_counts().sort_index()
            fig.add_trace(go.Bar(x=ry.index.astype(str), y=ry.values, marker_color=MUTED, name=ref_label,
                                 hovertemplate="%{x}: %{y} buys<extra>" + ref_label + "</extra>"))
        show(style(fig, 260, "New trades (buys) per year").update_layout(barmode="group"))


from costs import ZERODHA_BPS as ZB, per_side_bps  # noqa: E402

_BUY, _SELL, _ = per_side_bps()
COST_STEPS = [0, ZB, 20, 40]
COST_HELP = (f"{ZB:g} = Zerodha delivery charges (buy {_BUY:.2f} bps: STT 0.1% + stamp 0.015% + BSE txn 0.00375% + "
             f"SEBI Rs 10/cr + 18% GST on txn + SEBI; sell {_SELL:.2f} bps: the same without stamp; average per side, "
             "zero brokerage, flat DP charge left out). No slippage included: add a few bps for that. "
             "20 / 40 = with slippage / market impact.")


# ---------------------------------------------------------------- pages

STRATS = {
    "Base strategy @ 40 bps/side": ("summary.json", "daily_returns.csv"),
    "Volatility filter (drop top 10%) @ 12 bps/side": ("volfilter/summary.json", "volfilter/daily_returns.csv"),
}


def page_overview():
    """Headline numbers, growth of Rs 1 cr, drawdowns and monthly returns for one strategy."""
    st.title("NSE momentum backtest")
    st.caption("Nifty 500 universe · rank by 3-month return, hold top 20, sell below rank 30 · before tax · "
               + ("survivorship-biased, short and mostly bullish period (see README, Limitations)"
                  if DATASET["note"] is None else "10-year Yahoo data, larger survivorship bias (see sidebar)"))
    choice = st.radio("Strategy", list(STRATS), horizontal=True, label_visibility="collapsed")
    summ, r = load_json(STRATS[choice][0]), daily(STRATS[choice][1])
    if not need(summ, r):
        return
    p = summ["period"]
    st.caption(f"{p['start']} to {p['end']} ({p['years']} years) · cost {summ['config']['cost_bps']:g} bps "
               "per side · buy & hold has no costs")
    becomes = summ["rs_1cr_becomes_cr"]
    stat_tiles(summ["strategy_net"], summ["buy_and_hold"], becomes["strategy_net"], becomes["buy_and_hold"],
               summ["avg_annual_turnover_x"])

    eq = equity(r[list(RET_NAMES)]).rename(columns=RET_NAMES)
    st.subheader("Growth of Rs 1 crore")
    log = st.toggle("Log scale", value=False)
    show(growth_chart(eq, ENTITY, DASH, log=log))
    st.subheader("Drawdown")
    show(drawdown_chart(drawdown(eq[["Strategy (net)", "Buy & hold"]]), ENTITY))

    st.subheader("Monthly returns, strategy net")
    fig, tbl = monthly_heatmap(r["net"])
    show(fig)
    data_view(tbl, "Show monthly returns table (%)")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Calendar-year returns (%)")
        yearly = ((1 + r[list(RET_NAMES)].fillna(0)).groupby(r.index.year).prod() - 1).rename(columns=RET_NAMES)
        yearly.index.name = "Year"
        short = {"Strategy (net)": "Net", "Strategy (gross)": "Gross", "Equal-weight benchmark": "Equal-weight"}
        st.dataframe((yearly * 100).round(1).rename(columns=short), width="stretch")
        st.caption("First and last years are partial.")
    with c2:
        st.subheader("All statistics")
        rows = {RET_NAMES[k]: summ[v] for k, v in bt.RET_COLS.items()}
        stats_tbl = pd.DataFrame(rows).T
        stats_tbl[["CAGR", "Vol", "MaxDD"]] *= 100
        st.dataframe(stats_tbl.round(2).rename(columns={"CAGR": "CAGR %", "Vol": "Vol %", "MaxDD": "MaxDD %"}),
                     width="stretch")


TRADE_FILES = {
    "Base strategy @ 12 bps": "trades.csv",
    "Volatility filter (drop top 10%) @ 12 bps": "trades_volfilter90.csv",
    "Stop-loss 20% @ 12 bps": "stoploss/trades_stop_20.csv",
    "Stop-loss 25% @ 12 bps": "stoploss/trades_stop_25.csv",
}


def page_trades():
    """Filterable trade log with P&L distribution, holding-period scatter and per-stock totals."""
    st.title("Trades")
    st.caption("One row per holding period (buy → sell). P&L is net of costs. Open positions have no sell date.")
    for f in sorted((RES / "variants").glob("trades_*.csv")):
        TRADE_FILES.setdefault(f"Variant {f.stem.removeprefix('trades_')} @ 12 bps", f"variants/{f.name}")
    src = st.selectbox("Trade log", list(TRADE_FILES))
    td = load(TRADE_FILES[src], parse_dates=["buy_date", "sell_date"])
    if not need(td):
        return

    c1, c2, c3 = st.columns([2, 2, 3])
    syms = c1.multiselect("Stocks", sorted(td["symbol"].unique()), placeholder="All stocks")
    reasons = c2.multiselect("Exit reason", sorted(td["exit_reason"].dropna().unique()) + ["open"],
                             placeholder="All exits")
    lo, hi = td["buy_date"].min().date(), td["buy_date"].max().date()
    dates = c3.slider("Buy date", lo, hi, (lo, hi), format="YYYY-MM-DD")
    f = td[(td["buy_date"].dt.date >= dates[0]) & (td["buy_date"].dt.date <= dates[1])]
    if syms:
        f = f[f["symbol"].isin(syms)]
    if reasons:
        f = f[f["exit_reason"].fillna("open").isin(reasons)]
    closed = f[f["sell_date"].notna()]
    if closed.empty:
        st.info("No closed trades match these filters.")
        return

    wins, losses = closed[closed["net_pnl_pct"] > 0], closed[closed["net_pnl_pct"] <= 0]
    m = st.columns(6)
    m[0].metric("Closed trades", f"{len(closed)}", f"{len(f) - len(closed)} open", delta_color="off")
    m[1].metric("Win rate", f"{len(wins) / len(closed):.1%}")
    m[2].metric("Average net P&L", f"{closed['net_pnl_pct'].mean():+.2f}%",
                f"median {closed['net_pnl_pct'].median():+.2f}%", delta_color="off")
    m[3].metric("Average win", f"{wins['net_pnl_pct'].mean():+.1f}%" if len(wins) else "–")
    m[4].metric("Average loss", f"{losses['net_pnl_pct'].mean():+.1f}%" if len(losses) else "–")
    m[5].metric("Average holding", f"{closed['holding_days'].mean():.0f} days")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribution of net P&L per trade")
        fig = go.Figure()
        bins = dict(start=float(np.floor(closed["net_pnl_pct"].min() / 5) * 5), size=5)
        for name, d, col in (("Losses", losses, LOSS), ("Wins", wins, GAIN)):
            fig.add_trace(go.Histogram(x=d["net_pnl_pct"], name=f"{name} · {len(d)}", marker_color=col,
                                       xbins=bins, hovertemplate="%{x}%: %{y} trades<extra></extra>"))
        fig.update_layout(barmode="overlay", bargap=0.08)
        show(style(fig, 360, "Trades", hover="closest").update_xaxes(title_text="Net P&L %", ticksuffix="%"))
    with c2:
        st.subheader("Holding period vs return")
        fig = go.Figure()
        for name, d, col in (("Losses", losses, LOSS), ("Wins", wins, GAIN)):
            fig.add_trace(go.Scatter(
                x=d["holding_days"], y=d["net_pnl_pct"], mode="markers", name=name,
                marker=dict(color=col, size=8, opacity=0.75, line=dict(color=SURFACE, width=1)),
                customdata=d[["symbol", "buy_date"]].astype(str),
                hovertemplate="%{customdata[0]} (bought %{customdata[1]})<br>%{x} days, %{y:+.1f}%<extra></extra>"))
        show(style(fig, 360, "Net P&L %", hover="closest").update_xaxes(title_text="Holding days"))

    st.subheader("Total net P&L by stock (sum of trade %, top and bottom 12)")
    by = closed.groupby("symbol")["net_pnl_pct"].agg(["sum", "count"]).sort_values("sum")
    pick = pd.concat([by.head(12), by.tail(12)]).drop_duplicates() if len(by) > 24 else by
    fig = go.Figure(go.Bar(x=pick["sum"], y=pick.index, orientation="h",
                           marker_color=[GAIN if v > 0 else LOSS for v in pick["sum"]],
                           customdata=pick["count"], hovertemplate="%{y}: %{x:+.1f}% over %{customdata} trades<extra></extra>"))
    show(style(fig, max(300, 22 * len(pick)), hover="closest").update_xaxes(ticksuffix="%", showgrid=True, gridcolor=GRID))

    st.subheader("Trade log")
    st.dataframe(f, width="stretch", hide_index=True, column_config={
        "buy_date": st.column_config.DateColumn("buy_date"), "sell_date": st.column_config.DateColumn("sell_date"),
        "net_pnl_pct": st.column_config.NumberColumn("net_pnl_pct", format="%.2f%%"),
        "gross_pnl_pct": st.column_config.NumberColumn("gross_pnl_pct", format="%.2f%%")})
    st.download_button("Download filtered trades (CSV)", f.to_csv(index=False), "trades_filtered.csv")


def exp_costs():
    """Cost sensitivity: CAGR and Rs 1 cr outcome at each cost level vs the no-cost benchmarks."""
    df = load("sweeps/costs.csv")
    if not need(df):
        return
    st.caption("Same rules, different cost per side. Benchmarks are shown without costs.")
    colors = [SLOTS[0] if str(v).startswith("strategy") else
              (SLOTS[1] if "buy and hold" in v else MUTED) for v in df["variant"]]
    labels = [v.replace("strategy @ ", "Strategy @ ").replace("/side", "").replace(" (no costs)", "")
              .replace("buy and hold", "Buy & hold").replace("equal-weight benchmark", "Equal-weight") for v in df["variant"]]
    fig = go.Figure(go.Bar(x=labels, y=df["CAGR_%"], marker_color=colors, cliponaxis=False,
                           text=[f"{v:.1f}%" for v in df["CAGR_%"]], textposition="outside",
                           textfont_color=INK2, hovertemplate="%{x}: %{y:.1f}% CAGR<extra></extra>"))
    show(style(fig, 360, "CAGR %", hover="closest").update_layout(bargap=0.45)
         .update_yaxes(range=[0, df["CAGR_%"].max() * 1.15]).update_xaxes(tickangle=0))
    st.dataframe(df, width="stretch", hide_index=True)


def exp_volfilter():
    """Volatility-filter grid as a heatmap (window x share of most volatile stocks dropped)."""
    df = load("sweeps/volfilter.csv")
    if not need(df):
        return
    st.caption("Before ranking, drop the most volatile X% of liquid stocks. All settings are scored on the "
               "same common period, so the numbers differ slightly from the standalone run.")
    c1, c2 = st.columns(2)
    freq = c1.radio("Volatility from", ["daily", "weekly"], horizontal=True)
    metric = c2.radio("Metric", ["CAGR_%", "Sharpe", "MaxDD_%", "1cr_becomes_cr"], horizontal=True)
    off = df[df["vol_freq"] == "-"]
    sub = df[df["vol_freq"] == freq]
    rows = []
    for w in sorted(sub["vol_window"].astype(int).unique()):
        g = pd.concat([off.assign(vol_window=str(w)), sub[sub["vol_window"].astype(int) == w]])
        rows.append(g.set_index("drop_most_volatile_%")[metric].rename(f"{w}-day window"))
    grid = pd.DataFrame(rows)
    grid.columns = [f"drop {c}%" if c else "off" for c in grid.columns]
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=grid.index, colorscale=[[i / 6, c] for i, c in enumerate(SEQ_BLUE)],
        xgap=2, ygap=2, text=grid.values, texttemplate="%{text}",
        textfont=dict(size=13), hovertemplate="%{y}, %{x}: %{z}<extra></extra>",
        colorbar=dict(thickness=10, title=dict(text=metric, font_color=MUTED))))
    style(fig, 260, hover="closest").update_yaxes(gridcolor="rgba(0,0,0,0)", type="category")
    show(fig)
    st.caption("Darker = higher value. For MaxDD, higher (less negative) is better.")
    data_view(df, "Show full grid")


def exp_stoploss():
    """Stop-loss comparison: growth curves and how often stops helped vs hurt."""
    summ, r = load("stoploss/summary.csv"), daily("stoploss/daily_returns.csv")
    if not need(summ, r):
        return
    names = {"no_stop": "No stop", "stop_20": "Stop at -20%", "stop_25": "Stop at -25%"}
    colors = {n: SLOTS[i] for i, n in enumerate(names.values())}
    show(growth_chart(equity(r).rename(columns=names), colors, height=380))
    st.markdown("**Did stopped-out trades save money?** Each stopped trade is compared with the same trade "
                "in the no-stop run.")
    s = summ.set_index("variant").drop(index="no_stop", errors="ignore")
    fig = go.Figure()
    for col, name, colr in (("stops_saved_money", "Stop saved money", GAIN), ("stops_cost_money", "Stop cost money", LOSS)):
        fig.add_trace(go.Bar(x=[names.get(v, v) for v in s.index], y=s[col], name=name, marker_color=colr,
                             hovertemplate="%{x}: %{y} trades<extra>" + name + "</extra>"))
    show(style(fig, 300, "Stopped trades", hover="closest").update_layout(barmode="group", bargap=0.4, bargroupgap=0.1))
    st.dataframe(summ.set_index("variant").T.astype(str).replace("nan", ""), width="stretch")


def exp_variants():
    """Lookback / review-frequency variants: growth curves and CAGR vs drawdown scatter."""
    summ, r = load("variants/summary.csv"), daily("variants/daily_returns.csv")
    if not need(summ, r):
        return
    st.caption("3M/6M/12M lookback × review at month-end or every 30/45 days, all on the same common period, "
               "12 bps per side. The last column shows how CAGR moves when the review days shift.")
    names = list(summ["variant"])
    colors = {n: SLOTS[i % len(SLOTS)] for i, n in enumerate(names)}
    colors["equal_weight_bench"] = MUTED
    pick = st.multiselect("Variants", names, default=names)
    cols = [c for c in r.columns if c in pick or c == "equal_weight_bench"]
    show(growth_chart(equity(r[cols]), colors, {"equal_weight_bench": "dash"}, height=460)
         .update_layout(margin_t=80))

    st.markdown("**Return vs worst drawdown** (up and to the right is better)")
    s = summ[summ["variant"].isin(pick)]
    fig = go.Figure(go.Scatter(
        x=s["MaxDD_%"], y=s["CAGR_%"], mode="markers+text", text=s["variant"], textposition="top center",
        textfont=dict(color=INK2), marker=dict(size=12, color=[colors[v] for v in s["variant"]],
                                               line=dict(color=SURFACE, width=2)),
        customdata=s[["Sharpe", "trades"]],
        hovertemplate="%{text}<br>CAGR %{y:.1f}%, MaxDD %{x:.1f}%<br>Sharpe %{customdata[0]}, "
                      "%{customdata[1]} trades<extra></extra>"))
    show(style(fig, 360, "CAGR %", hover="closest").update_xaxes(title_text="Max drawdown %", showgrid=True,
                                                                gridcolor=GRID))
    st.dataframe(summ, width="stretch", hide_index=True)


MARKET_CASES = {"No filter": {}, "200 EMA, daily": dict(market_ema=200), "100 EMA, daily": dict(market_ema=100),
                 "200 EMA, monthly": dict(market_ema=200, market_check="monthly"),
                 "100 EMA, monthly": dict(market_ema=100, market_check="monthly")}


def exp_market_filter():
    """Live: hold cash while the index is below its 200/100-day EMA, checked daily or monthly."""
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    st.caption("Sell everything and hold cash (earning the deposit rate) while the index closes below its EMA; "
               "buy the current momentum picks back when it closes above. Exits and re-entries pay the trading "
               "cost. Benchmarks stay fully invested.")
    c1, c2, c3 = st.columns(3)
    idx = c1.radio("Signal index", ["Nifty 50", "Nifty 500"], horizontal=True, key="mf_idx")
    cost = c2.select_slider("Cost per side (bps)", COST_STEPS, ZB, key="mf_cost", help=COST_HELP)
    cash = c3.slider("Cash return (% a year)", 0.0, 8.0, 6.0, 0.5, key="mf_cash")
    name = idx.lower().replace(" ", "") + ("_long" if DATASET.get("long_index") else "")
    if not ingest.index_csv(name).exists():
        st.warning(f"{idx} index data not downloaded. Run `python -c \"import ingest; ingest.load_index('{name}')\"` "
                   "(needs yfinance).")
        return
    res = {}
    for label, kw in MARKET_CASES.items():
        cfg = dict(cost_bps=float(cost), **kw)
        if kw:
            cfg.update(market_index=name, cash_rate=cash / 100)
        res[label] = run_cached(str(DB), tuple(sorted(cfg.items())))[0]
    colors = {"No filter": MUTED, "200 EMA, daily": SLOTS[0], "100 EMA, daily": SLOTS[1],
              "200 EMA, monthly": SLOTS[2], "100 EMA, monthly": SLOTS[3]}
    rows = []
    for label, out in res.items():
        stt, yrs = bt.stats(out["net"]), len(out) / bt.days_per_year(out.index)
        inv = out["invested"] if "invested" in out else pd.Series(1.0, index=out.index)
        rows.append({"Rule": label, "CAGR %": stt["CAGR"] * 100, "Sharpe": stt["Sharpe(rf=0)"], "Max DD %": stt["MaxDD"] * 100,
                     "Rs 1 cr becomes (cr)": (1 + out["net"]).prod(), "Time invested %": inv.mean() * 100,
                     "Switches a year": (inv > 0).astype(int).diff().abs().sum() / yrs,
                     "Annual turnover (x)": out["turnover"].mean() * bt.days_per_year(out.index)})
    tbl = pd.DataFrame(rows).set_index("Rule").round(2)
    st.dataframe(tbl, width="stretch")
    st.caption("Daily checks react faster but whipsaw (many switches, extra costs); monthly checks switch rarely. "
               "On the 10-year data the monthly rules' smaller drawdown leans heavily on one exit, 2 Mar 2020, just "
               "before the COVID crash; treat the result as one historical path, not a guarantee.")
    show(growth_chart(equity(pd.DataFrame({k: v["net"] for k, v in res.items()})), colors, {"No filter": "dash"}))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Drawdown**")
        show(drawdown_chart(drawdown(equity(pd.DataFrame({k: v["net"] for k, v in res.items()}))), colors, height=320))
    with c2:
        pick = st.selectbox("Show when the strategy was in cash for", list(MARKET_CASES)[1:], index=2, key="mf_pick")
        inv = res[pick]["invested"]
        fig = go.Figure(go.Scatter(x=inv.index, y=inv * 100, mode="lines", line=dict(color=colors[pick], width=1),
                                   fill="tozeroy", name="Invested", hovertemplate="%{y:.0f}% in stocks"))
        show(style(fig, 260, "% in stocks (0 = cash)").update_yaxes(range=[0, 105]))


GRID_DIMS = {"lookback": ["3M", "6M", "9M", "12M"], "review_days": [15, 30, 45], "stop_loss": ["none", "20%", "25%"],
             "vol_filter": ["without", "with"], "market_filter": ["none", "nifty50_200ema"]}


VOL_DEF_LABEL = {"tv_month": "TradingView Volatility 1M (avg daily high-low range, 30 calendar days)",
                 "tv_week": "TradingView Volatility 1W (avg daily high-low range, 7 calendar days)",
                 "std63": "63-day daily return std"}


GRID_LABELS = {"grid": "63-day return std (backtest default)", "grid_tv1m": "TradingView Volatility 1M"}


def grid_pick(key: str) -> str:
    """Pick which grid run to show when several exist (results/<dataset>/grid*, one per volatility measure)."""
    dirs = [d.name for d in sorted(RES.glob("grid*")) if (d / "summary.csv").exists()]
    if len(dirs) <= 1:
        return dirs[0] if dirs else "grid"
    dirs.sort(key=lambda d: d != "grid")                       # main grid first
    return st.radio("Volatility filter measured by", dirs, horizontal=True, key=key,
                    format_func=lambda d: GRID_LABELS.get(d, d),
                    help="The same 144 combinations, run with each volatility measure. 63-day return std = standard "
                         "deviation of daily close-to-close returns over 63 trading days. TradingView Volatility 1M = "
                         "the TradingView screener column: average daily (high - low) / low over 30 calendar days.")


def vol_def(df) -> str:
    """Volatility measure a grid summary was run with (older files: std63)."""
    return df["vol_definition"].iloc[0] if "vol_definition" in df else "std63"


def exp_grid():
    """Full parameter grid (grid.py): heatmap of lookback x review for chosen stop / vol / market settings."""
    gd = grid_pick("g_dir")
    summ, r = load(f"{gd}/summary.csv"), daily(f"{gd}/daily_returns.csv")
    if summ is None or r is None:
        st.info("No parameter grid for this dataset. It is run for the Nifty 250 dataset "
                "(`DATASET=nifty250tv ./run_all.sh`) or with `python grid.py --db <db> --out <results>/grid`.")
        return
    st.caption(f"{len(summ)} runs, same period ({r.index[0].date()} to {r.index[-1].date()}), 12 bps per side. "
               f"Volatility filter = drop the 10% most volatile stocks by {VOL_DEF_LABEL.get(vol_def(summ))}. "
               "Market filter = sell all "
               "while the Nifty 50 closes below its 200-day EMA (daily check), cash earns 6%."
               + (" Reinvestment: exits only (winners never trimmed; exit cash buys the new entrants)."
                  if summ.get("reinvest", pd.Series(["equal_weight"])).iloc[0] == "exits_only" else
                  " Reinvestment: all holdings reset to equal weight at each review."))
    c1, c2, c3, c4 = st.columns(4)
    stop = c1.radio("Stop-loss", GRID_DIMS["stop_loss"], horizontal=True, key="g_stop")
    vol = c2.radio("Volatility filter", GRID_DIMS["vol_filter"], horizontal=True, key="g_vol")
    mkt = c3.radio("Market filter", GRID_DIMS["market_filter"], horizontal=True, key="g_mkt",
                   format_func=lambda v: "Nifty 50 > 200 EMA" if v != "none" else "none")
    metric = c4.radio("Metric", [m for m in ["CAGR_%", "CAGR_after_tax_%", "Sharpe", "MaxDD_%", "1cr_becomes_cr"]
                                 if m in summ], horizontal=True, key="g_metric")
    sub = summ[(summ["stop_loss"] == stop) & (summ["vol_filter"] == vol) & (summ["market_filter"] == mkt)]
    hm = sub.pivot(index="lookback", columns="review_days", values=metric).reindex(GRID_DIMS["lookback"])
    hm.columns = [f"every {c} days" for c in hm.columns]
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=hm.columns, y=hm.index, colorscale=[[i / 6, c] for i, c in enumerate(SEQ_BLUE)],
        xgap=2, ygap=2, text=hm.values, texttemplate="%{text}", textfont=dict(size=13),
        hovertemplate="%{y} lookback, review %{x}: %{z}<extra></extra>",
        colorbar=dict(thickness=10, title=dict(text=metric, font_color=MUTED))))
    show(style(fig, 280, hover="closest").update_yaxes(gridcolor="rgba(0,0,0,0)", type="category"))
    st.caption("Darker = higher value. For MaxDD, higher (less negative) is better.")

    st.markdown("**Average effect of each setting** (mean over all runs that use it)")
    cols = st.columns(len(GRID_DIMS))
    for col, dim in zip(cols, GRID_DIMS):
        g = summ.groupby(dim)[["CAGR_%", "Sharpe", "MaxDD_%"]].mean().round(2).reindex(GRID_DIMS[dim])
        col.dataframe(g, width="stretch")

    bench = [c for c in ("equal_weight_universe", "nifty50_price_index") if c in r]
    top = list(summ.nlargest(5, metric if metric != "MaxDD_%" else "Sharpe")["run"])
    pick = st.multiselect("Growth of Rs 1 for", list(summ["run"]), default=top[:4], key="g_pick")
    colors = {n: SLOTS[i % len(SLOTS)] for i, n in enumerate(pick)}
    colors.update({b: MUTED for b in bench})
    show(growth_chart(equity(r[pick + bench]), colors, {b: "dash" for b in bench}, height=420))
    st.dataframe(summ.sort_values(metric, ascending=False), width="stretch", hide_index=True)
    data_view(load(f"{gd}/benchmarks.csv"), "Benchmarks")


def page_experiments():
    """Tabs for each experiment saved by run_all.sh."""
    st.title("Experiments")
    tabs = st.tabs(["Costs", "Volatility filter", "Stop-loss", "Lookback & review frequency", "Market filter (EMA)",
                    "Parameter grid"])
    for tab, fn in zip(tabs, (exp_costs, exp_volfilter, exp_stoploss, exp_variants, exp_market_filter, exp_grid)):
        with tab:
            fn()


SEGMENT_LABELS = {"all": "All stocks", "large": "Large cap", "mid": "Mid cap", "small": "Small cap"}
SEGMENT_COLORS = {"All stocks": MUTED, "Large cap": SLOTS[0], "Mid cap": SLOTS[1], "Small cap": SLOTS[2]}
METHODS = {"Official NSE lists": "official", "Point-in-time liquidity rank": "liquidity"}
METHOD_HELP = ("Official: today's Nifty 100 (large), Midcap 150 (mid), Smallcap 250 (small), applied to the "
               "whole history, so it has look-ahead bias (stocks that grew into large caps count as large from "
               "the start). Liquidity rank: at each monthly review, rank stocks by 20-day average traded value; "
               "top 100 = large, next 150 = mid, rest = small. Uses only data known at the time (no look-ahead), "
               "but traded value is a proxy for market cap.")


def segments_ready(method: str) -> bool:
    """For the official method, check the NSE lists exist; show how to get them if not."""
    if method == "official" and not paths.SEGMENTS_CSV.exists():
        st.warning("Official segment lists not found. Run `python pipeline.py segments` in the repo root, then reload.")
        return False
    return True


@st.cache_resource(show_spinner="Loading prices from the database ...")
def panel(db: str):
    """Price and traded-value tables from a DuckDB file, loaded once per session per database."""
    return bt.load_panel(db)


@st.cache_data(show_spinner="Running backtest ...")
def run_cached(db: str, cfg_items: tuple):
    """Run backtest.run on db for a Cfg (passed as a hashable tuple) and return daily returns + report."""
    cfg = bt.Cfg(**dict(cfg_items))
    px, to = panel(db)
    hl = high_low_panel(db) if cfg.vol_freq in bt.TV_VOL_DAYS else (None, None)
    volume = volume_panel(db) if cfg.vr_min else None
    out, _ = bt.run(px, to, cfg, None, *hl, volume=volume)
    return out, bt.report(out, cfg)


@st.cache_resource(show_spinner="Loading daily highs and lows ...")
def high_low_panel(db: str):
    """Adjusted high and low tables (for the TradingView volatility measures)."""
    return bt.load_high_low(db)


@st.cache_resource(show_spinner="Loading daily volumes ...")
def volume_panel(db: str):
    """Split-adjusted daily volume table (for the volume-ratio entry filter)."""
    return bt.load_volume(db)


VOLUME_FILTERS = {"Off": 0.0, "V1: 20D/60D volume > 1.0": 1.0, "V2: 20D/60D volume > 1.2": 1.2,
                  "V3: 20D/60D volume > 1.5": 1.5}
VOL_MEASURES = {"Daily return std (window)": "daily", "Weekly return std (window)": "weekly",
                "TradingView Volatility 1M": "tv_month", "TradingView Volatility 1W": "tv_week"}
REVIEW_OPTIONS = {"Month-end (default)": 0, **{f"Every {n} days": n for n in range(5, 61, 5)}}


@st.cache_resource(show_spinner="Loading prices from the database ...")
def ohlc_panel(db: str):
    """Close, open, low and traded-value tables for the share-based stop-loss engine."""
    from stoploss_backtest import load as load_ohlc
    return load_ohlc(db)


@st.cache_data(show_spinner="Loading the USD/INR rate ...")
def inr_rate(db: str) -> pd.Series:
    """Rupees per US dollar (Yahoo INR=X) on the dataset's dates."""
    import fx
    return fx.usd_inr(ohlc_panel(db)[0].index)


def to_inr(r: pd.Series, db: str) -> pd.Series:
    """Daily returns in US dollars -> the same holdings valued in rupees: (1 + r) x (1 + change in USD/INR) - 1."""
    rate = inr_rate(db).reindex(r.index)
    prev = inr_rate(db).shift(1).reindex(r.index)
    return (1 + r) * (rate / prev).fillna(1.0) - 1


@st.cache_data(show_spinner="Running backtest (share-based engine) ...")
def run_stop_cached(db: str, cfg_items: tuple, stop: float, tax_items: tuple = (), reinvest: str = "equal_weight",
                    liquid_items: tuple = (), hedge_items: tuple = (), infuse_items: tuple = (), ce_items: tuple = (),
                    sip_items: tuple = ()):
    """Share-based engine (stoploss_backtest.simulate) with an optional stop-loss and capital gains tax, framed
    like run_cached's output. Benchmarks come from backtest.run with the same settings.
    On the US-dollar world dataset, tax is worked out on the rupee gain (foreign ETFs held from India).
    Returns (out, report, trades, tax_log); tax_log is None without tax."""
    from stoploss_backtest import InfuseCfg, LiquidCfg, SipCfg, simulate, xirr
    from tax import TaxCfg
    cfg = bt.Cfg(**dict(cfg_items))
    liquid = LiquidCfg(**dict(liquid_items)) if liquid_items else None
    from hedge import HedgeCfg
    hedge = HedgeCfg(**dict(hedge_items)) if hedge_items else None
    infuse = InfuseCfg(**dict(infuse_items)) if infuse_items else None
    sip = SipCfg(**dict(sip_items)) if sip_items else None
    tax = TaxCfg(**dict(tax_items)) if tax_items else None
    base, _ = run_cached(db, cfg_items)                    # same period and benchmarks
    close, opn, low, to = ohlc_panel(db)
    market = None
    if cfg.market_ema:
        market = bt.market_on(close.index, ingest.load_index(cfg.market_index), cfg)
    from chandelier import ChandelierCfg
    from ema_exit import EmaExitCfg
    ce_kw = dict(ce_items)
    ce_kind = ce_kw.pop("kind", "chandelier")
    ce = (EmaExitCfg(**ce_kw) if ce_kind == "ema" else ChandelierCfg(**ce_kw)) if ce_items else None
    high = high_low_panel(db)[0] if cfg.vol_freq in bt.TV_VOL_DAYS or isinstance(ce, ChandelierCfg) else None
    volume = volume_panel(db) if cfg.vr_min else None
    tax_fx = None
    if tax and pathlib.Path(db) == paths.DB_WORLD_USD:     # rupees per dollar, 1.0 on the first day of the run
        rate = inr_rate(db)
        tax_fx = rate / rate[rate.index >= pd.Timestamp(cfg.start)].iloc[0]
    ret, turn, td = simulate(close, opn, low, to, cfg, stop, None, market, tax, reinvest, high, liquid, volume, hedge,
                             infuse=infuse, ce=ce, sip=sip, tax_fx=tax_fx)
    tax_log = td.attrs.get("tax_log") if tax else None
    out = base.copy()
    out["net"] = ret.reindex(out.index).fillna(0.0)
    out["turnover"] = turn.reindex(out.index).fillna(0.0)
    out["gross"] = out["net"] + out["turnover"] * cfg.cost_bps / 1e4   # approx.: costs added back
    out = out.drop(columns=["invested"], errors="ignore")
    rep = bt.report(out, cfg)
    rep["config"]["stop_loss"] = stop
    rep["config"]["reinvest"] = reinvest
    if reinvest == "profit_spread":
        sl = td.attrs.get("spread_log", pd.DataFrame())
        start = pd.Timestamp(out.index[0]).date()
        rep["spread_log"] = sl[sl["date"] >= start].reset_index(drop=True) if len(sl) else sl
    if ce:
        rep["config"]["ema_exit" if ce_kind == "ema" else "chandelier_exit"] = ce_kw
    rep["max_stock_weight"] = td.attrs.get("max_weight")
    if tax:
        rep["config"]["tax"] = dict(tax_items)
    if hedge:
        rep["config"]["put_hedge"] = dict(hedge_items)
        log = td.attrs["hedge_log"]
        start = pd.Timestamp(out.index[0]).date()
        rep["hedge_log"] = log[log["date"] >= start].reset_index(drop=True) if len(log) else log
    if liquid:
        rep["config"]["liquid_fund"] = dict(liquid_items)
        rep["liquid_log"] = td.attrs["liquid_log"]
        rep["liquid_balance"] = td.attrs["liquid_balance"]
        rep["liquid_interest"] = td.attrs["liquid_interest"]
        money_end = float(td.attrs["infuse_money"].iloc[-1]) if infuse or sip else float((1 + ret).prod())
        rep["liquid_share_end"] = td.attrs["liquid_end"] / money_end   # fund / (trading + fund)
    if infuse:
        rep["config"]["capital_infusion"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in infuse_items}
        rep["infusion"] = infusion_report(out, td, xirr)
    if sip:
        rep["config"]["sip"] = dict(sip_items)
        rep["sip"] = infusion_report(out, td, xirr)
        lg = td.attrs["sip_log"]
        lg = lg[pd.to_datetime(lg["date"]) >= out.index[0]].reset_index(drop=True)
        base = rep["sip"]["base"]
        rep["sip"]["sip_log"] = lg.assign(amount=lg["amount"] / base, portfolio_before=lg["portfolio_before"] / base)
    return out, rep, td, tax_log


def infusion_report(out: pd.DataFrame, td: pd.DataFrame, xirr) -> dict:
    """Money view of a run with outside capital, rescaled so Rs 1 cr is invested on the first day of out: daily money
    value, cumulative capital put in, the additions log, total added, end value and XIRR (money-weighted return)."""
    first, last = out.index[0], out.index[-1]
    m = td.attrs["infuse_money"].loc[first:last]
    flows = td.attrs["infuse_flows"].loc[first:last]
    base = (m.iloc[0] - flows.get(first, 0.0)) / (1 + out["net"].iloc[0])   # money the day before the first day
    m, flows = m / base, flows / base
    log = td.attrs.get("infuse_log", pd.DataFrame(columns=["date", "portfolio_before", "amount"]))
    log = log[pd.to_datetime(log["date"]) >= first].reset_index(drop=True) if len(log) else log
    if len(log):
        log = log.assign(portfolio_before=log["portfolio_before"] / base, amount=log["amount"] / base)
    put_in = (1 + flows.reindex(m.index).fillna(0.0).cumsum())
    cf = [(first - pd.Timedelta(days=1), -1.0)] + [(d, -a) for d, a in flows.items()] + [(last, float(m.iloc[-1]))]
    return dict(money=m, put_in=put_in, log=log, added=float(flows.sum()), end=float(m.iloc[-1]),
                xirr=xirr(cf), n=len(log), base=base)


WORLD_EW_LABEL = "World equal-weight (all indices)"


@st.cache_data
def world_list(mtime: float) -> pd.DataFrame:
    """data/world_indices_list.csv (written by world_import.py)."""
    return pd.read_csv(paths.WORLD_LIST)


def world_names() -> list:
    """Tickers of the world index database, oldest history first."""
    return world_list(paths.WORLD_LIST.stat().st_mtime)["ticker"].tolist()


def world_list_expander():
    """Collapsible table of the indices in the world database: country, currency, history, cleaning notes."""
    lst = world_list(paths.WORLD_LIST.stat().st_mtime)
    with st.expander(f"The {len(lst)} indices in this dataset (TradingView exports, local currency)"):
        st.caption("first / last = first and last trading day kept. A market holiday repeats the last close for up to "
                   "5 trading days; longer closures (Greece 2015, Sri Lanka 2020) leave the index unpriced, so it is "
                   "not bought and is sold at the next review. Rebuild with `python world_import.py`.")
        cols = ["file"] + ([] if DATASET.get("usd") else ["usd_first", "fx_notes"])
        st.dataframe(lst.drop(columns=[c for c in cols if c in lst]), width="stretch", hide_index=True)
        if DATASET.get("usd"):
            st.caption("usd_first = first day with a US-dollar price (both the index and its exchange rate exist). "
                       "fx_notes: bad Yahoo ticks dropped and periods with no rate (no USD price: the index is not "
                       "bought and is sold at the next review). Yahoo dates some currency moves a day or a few late "
                       "(ARS devaluation 13 Dec 2023 shown on 14 Dec; Chile's Jul 2022 intervention).")


def base_rules_text() -> str:
    """How the 'Default rules' comparison line is set up for the selected dataset."""
    b = bt.Cfg(**DATASET.get("base", {}))
    what = "indices" if DATASET.get("world") else "stocks"
    return (f"{b.lookback}-day ROC, top {b.top_n} {what}, sell below rank {b.buffer}, month-end review, all {what}")


STOP_OPTIONS = {"None": 0.0, "20% below entry": 0.20, "25% below entry": 0.25}
REINVEST_OPTIONS = {"Exits only – winners never trimmed": "exits_only",
                    "Reset all holdings to equal weight": "equal_weight",
                    "Spread exit profit across all holdings": "profit_spread"}


def page_run():
    """Rerun the backtest with custom rules and compare it with the default rules at the same cost."""
    st.title("Run a backtest")
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    st.caption(f"Changes the rules and reruns the full backtest on {DB.relative_to(paths.ROOT)} (a few seconds). "
               "Compared with the default rules at the same cost.")
    world = bool(DATASET.get("world"))        # world equity indices: no volume, no NSE segments, no Nifty hedge
    if world:
        if DATASET.get("end"):
            st.info(f"Backtest period: from the start date below (earliest {pd.Timestamp(DATASET['min_start']):%d %b %Y}) "
                    f"to **{pd.Timestamp(DATASET['end']):%d %b %Y}**; later prices are not used. Signals use the data "
                    "before the start date.")
        world_list_expander()
    d = bt.Cfg(**DATASET.get("base", {}))
    unit = "indices" if world else "stocks"
    with st.form("cfg"):
        c1, c2, c3 = st.columns(3)
        lookback = c1.select_slider("Lookback (trading days)", [21, 42, 63, 126, 189, 252], d.lookback,
                                    help="Momentum (ROC) = % price change over this many TRADING days (market days "
                                         "only, weekends and holidays skipped). 21 ≈ 1 month, 63 ≈ 3 months, "
                                         "126 ≈ 6 months, 189 ≈ 9 months, 252 ≈ 12 months.")
        review = c1.selectbox("Review period", list(REVIEW_OPTIONS),
                              help="How often holdings are re-ranked and reset to equal weight. Every N days counts "
                                   "calendar days from the start date (first trading day on/after each date).")
        stop_label = c1.selectbox("Stop-loss", list(STOP_OPTIONS),
                                  help="Sell when the day's low touches entry price x (1 - stop); fill at the stop, "
                                       "or at the open if the stock gaps below it. The cash waits for the next "
                                       "review. Uses the share-based engine (stoploss_backtest.py).")
        reinvest_label = c1.selectbox(
            "Reinvestment", list(REINVEST_OPTIONS),
            help="Exits only: a holding that stays is never trimmed or topped up; profit is booked only when it exits "
                 "(rank below the sell rank, stop-loss, market filter), and that cash is split equally across the new "
                 "entrants. Reset: at every review all holdings go back to equal weight (winners trimmed). Spread "
                 "exit profit: as exits only, but when the exits since the last review made a net profit, the exited "
                 "capital (plus idle cash) goes to the new entrants and the net profit is split equally across ALL "
                 "holdings; with a net loss everything goes to the new entrants.")
        top_n = c1.slider(f"{unit.capitalize()} held (top N)", 1 if world else 5, 20 if world else 50, d.top_n,
                          help=f"Number of {unit} in the portfolio. New buys come from the best-ranked {unit} not "
                               "already held, until there are N holdings.")
        buffer = c1.slider("Sell when rank falls below", 1 if world else 5, 40 if world else 100, d.buffer,
                           help="must be ≥ top N. Ignored for holdings when the Chandelier Exit is on.")
        cost = c2.slider("Cost per side (bps)", 0.0, 60.0, DATASET.get("cost_bps", ZB), 0.1,
                         help=("Index ETF / futures trading cost per side, incl. spread (no STT model for "
                               "world indices). " if world else "") + COST_HELP)
        if world:
            adtv = 0.0
            c2.caption("No volume data for indices: the liquidity filter is off.")
        else:
            adtv = c2.slider("Min avg daily traded value (Rs crore)", 0.0, 10.0, d.min_adtv_cr, 0.5,
                             help="Liquidity filter: a stock is eligible only if its average daily traded value "
                                  "(close × volume) over the last 20 TRADING days is at least this much. "
                                  "Holdings that fall below it are sold at the next review.")
        start = c2.date_input("Start date", pd.Timestamp(DATASET.get("default_start", d.start)),
                              min_value=pd.Timestamp(DATASET.get("min_start", "2005-01-01")),
                              help="Results are measured from this date (earliest 1 Jan 2005). With 'Every N days' "
                                   "reviews, the review schedule also starts here. Earlier data is still used to "
                                   "compute signals. For dates before 2015 pick the 'long history' dataset in the "
                                   "sidebar; the other datasets start later, so an earlier date just starts when "
                                   "their data does.")
        drop = c3.slider("Drop most volatile (%)", 0, 50, 0, 1,
                         help="Volatility filter: at each review, remove this share of the most volatile liquid "
                              "stocks before ranking (10 = drop the top 10%; any whole % from 0 to 50, e.g. 7 or "
                              "12). 0 = filter off. Use the arrow keys for single steps. Volatility uses the "
                              "window and frequency below.")
        vwin = c3.select_slider("Volatility window (trading days)", [21, 42, 63, 126, 252], d.vol_window,
                                help="Volatility is measured over the last N TRADING days (market days only; "
                                     "weekends and holidays are skipped). 21 ≈ 1 month, 42 ≈ 2 months, "
                                     "63 ≈ 3 months (default), 126 ≈ 6 months, 252 ≈ 1 year. Used only when "
                                     "'Drop most volatile' is above 0, and only for the return-std measures "
                                     "(the TradingView measures use a fixed 30 / 7 calendar days).")
        vfreq = c3.selectbox("Volatility measure", list(VOL_MEASURES),
                             help="TradingView 1M / 1W: exactly the TradingView screener's 'Volatility' column "
                                  "(Month / Week): average daily range (high − low) / low × 100 over the last 30 / 7 "
                                  "CALENDAR days. Use it to build the same shortlist on tradingview.com; the window "
                                  "slider above is ignored. Daily / weekly return std: standard deviation of daily "
                                  "(or 5-day) returns over the window, annualised.")
        vol_hold = c3.toggle("Volatility filter on new entries only", value=False,
                             help="Off (default): at each review a holding that is now among the most volatile is "
                                  "sold, whatever its rank. On: the volatility filter only blocks NEW buys; stocks "
                                  "already held skip the volatility test and are kept or sold by rank (buffer) as "
                                  "usual. Other filters (liquidity, price, segment) still apply to holdings. Used "
                                  "only when 'Drop most volatile' is above 0.")
        v1, v2 = st.columns([1, 2])
        if world:                                   # no volume in the index exports
            vr_label, vr_cap = "Off", "Any rank"
        else:
            vr_label = v1.selectbox("Volume filter (new entries only)", list(VOLUME_FILTERS),
                                    help="A stock may be BOUGHT only if its average daily volume over the last 20 trading "
                                         "days divided by its average over the last 60 trading days (which include those "
                                         "20) is above the threshold. Split/bonus-adjusted share volume. Stocks already "
                                         "held are never tested, so they are kept or sold by rank as usual. Vacancies are "
                                         "filled with the best ROC-ranked stocks that pass.")
            vr_cap = v2.radio("New entries may come from", ["Any rank", "Ranks within the sell rank only"],
                              horizontal=True,
                              help="Any rank: walk down the ROC ranking until a stock passes the volume filter. "
                                   "Within the sell rank: a new buy must also rank within 'Sell when rank falls below' "
                                   "(30 by default), so it is not sold again at the next review; a slot with no such "
                                   "stock stays empty (equal-weight reset: the money is spread over the other holdings; "
                                   "exits only: it waits in cash for the next entrant).")
        c4, c5 = st.columns([1, 2])
        excluded = []
        if world:                                   # NSE size segments do not apply; choose the universe instead
            seg_label, method_label = SEGMENT_LABELS["all"], list(METHODS)[0]
            names = world_names()
            excluded = c4.multiselect(
                "Leave out indices", names, default=[], placeholder="None (all indices)",
                help="These indices are never bought and are left out of buy & hold and the equal-weight "
                     "benchmark. Prices are in local currency, so indices in high-inflation currencies (Argentina "
                     "ARS, Turkey TRY, Pakistan PKR, Sri Lanka LKR...) show big local gains that were much smaller "
                     "in dollars or rupees and can dominate a momentum ranking; the remaining overlaps (Hong Kong China "
                     "Enterprises vs CSI 300 / Hang Seng, Nasdaq 100 vs S&P 500, Thailand MAI vs SET 50) can also be "
                     "left out to keep one index per country.")
            c5.caption(("Prices in US dollars: each index's daily OHLC ÷ Yahoo's USD rate that day (fx.py drops bad "
                        "ticks). " if DATASET.get("usd") else "Prices in each index's local currency, no currency "
                        "conversion. ") + "Price indices (no dividends) except the DAX. Volume is not available, so the "
                       "volume filter, liquidity filter and size segments are hidden.")
        else:
            seg_label = c4.selectbox("Market-cap segment", list(SEGMENT_LABELS.values()),
                                     help="Trade only stocks in this segment; buy & hold uses the same segment.")
            method_label = c5.radio("Classify size by", list(METHODS), horizontal=True, help=METHOD_HELP)
        c6, c7, c8, c9 = st.columns(4)
        mkt = c6.selectbox("Market filter (go to cash)", ["Off", "Index below 200-day EMA", "Index below 100-day EMA"],
                           help="Sell everything and hold cash while the index closes below its EMA; buy back "
                                "when it closes above again. The 200 / 100-day EMA (exponential moving average) is "
                                "over TRADING days: 200 ≈ 10 months, 100 ≈ 5 months.")
        if world:
            mkt_index = c7.selectbox("Index", [WORLD_EW_LABEL, *world_names()],
                                     help="Index whose close is compared with its EMA, in the dataset's currency. World "
                                          "equal-weight = the average daily return of every index priced that day.")
        else:
            mkt_index = c7.radio("Index", ["Nifty 50", "Nifty 500"], horizontal=True,
                                 help="Index whose close is compared with its EMA (price index from Yahoo Finance).")
        mkt_check = c8.radio("Check", ["daily", "monthly"], horizontal=True,
                             format_func=lambda v: "at each review" if v == "monthly" else v,
                             help="daily: act the day after any close across the EMA. at each review: only on "
                                  "review dates.")
        usd = bool(DATASET.get("usd"))
        tbill = usd and c9.toggle("Cash earns the US T-bill rate", value=True,
                                  help="While the market filter has you in cash, the dollars earn the 13-week US "
                                       "T-bill yield of that day (Yahoo ^IRX: about 0% in 2009-15 and 2020-21, "
                                       "5% in 2023-24). Off = the fixed rate below.")
        cash_rate = c9.slider("Fixed cash return (% a year)" if usd else "Cash return (% a year)", 0.0, 8.0,
                              6.0, 0.5, disabled=tbill, help="FD / liquid fund rate while in cash")
        t1, t2, t3, t4, t5 = st.columns(5)
        if usd:
            tax_on = t1.toggle("Indian tax on foreign ETFs", value=False,
                               help="Tax for an Indian resident holding US-listed ETFs: each gain is worked out "
                                    "in RUPEES (sale value at that day's USD/INR minus cost at the buy day's "
                                    "rate, so the currency gain is taxed too), FIFO lots, loss set-off and "
                                    "carry-forward, paid from the portfolio after each financial year. Held 24 "
                                    "months or less = short-term at your slab rate; longer = 12.5% LTCG with no "
                                    "Rs 1.25 lakh exemption. TCS under LRS is not modelled (it is an advance "
                                    "tax you get back).")
            stcg = t2.number_input("Slab rate % (held ≤ 24 months)", 0.0, 50.0, 30.0, 0.5,
                                   help="Short-term gains on foreign ETFs are added to your income and taxed at "
                                        "your slab rate. Include any surcharge here (e.g. 30% + 10% surcharge = "
                                        "33%).")
            ltcg = t3.number_input("LTCG % (held > 24 months)", 0.0, 50.0, 12.5, 0.5,
                                   help="12.5% without indexation, no yearly exemption")
        else:
            tax_on = t1.toggle("Capital gains tax", value=False,
                               help="Pay Indian capital gains tax on realised gains each financial year (FIFO "
                                    "lots, loss set-off and carry-forward), from the portfolio, so less is "
                                    "reinvested. Uses the share-based engine (see tax.py).")
            stcg = t2.number_input("STCG % (held ≤ 12 months)", 0.0, 50.0, 20.0, 0.5,
                                   help="Short-term capital gains tax on shares held 12 months or less (calendar "
                                        "months, from buy date to sell date). 20% for listed equity since 23 Jul "
                                        "2024.")
            ltcg = t3.number_input("LTCG % (held > 12 months)", 0.0, 50.0, 12.5, 0.5,
                                   help="On gains above the Rs 1.25 lakh yearly exemption")
        cess = t4.number_input("Cess % on tax", 0.0, 10.0, 4.0, 0.5, help="Surcharge is not modelled")
        capital = t5.number_input("Starting capital (Rs lakh)", 1.0, 100000.0, 100.0, 10.0,
                                  help="Only affects the Rs 1.25 lakh LTCG exemption; results are per Rs 1 cr")
        st.markdown("**Ranking add-ons** (all off = rank by plain ROC over the lookback above)")
        r1, r2, r3, r4, r5 = st.columns(5)
        blend = r1.multiselect("Blend lookbacks", ["3M", "6M", "9M", "12M"], default=[],
                               help="#2 — Rank on several lookbacks at once: each ROC is turned into a z-score across "
                                    "stocks and the z-scores are averaged (NSE's momentum indices use 6M + 12M). "
                                    "Empty = use the single Lookback above.")
        risk_adj = r2.toggle("Risk-adjusted ROC", value=False,
                             help="#1 — Divide each ROC by the stock's annualised volatility of daily returns over the "
                                  "past 252 trading days (return per unit of risk, as in the Nifty200 Momentum 30 "
                                  "index). Favours steady climbers over spikes.")
        skip_m = r3.toggle("Skip last month (12-1)", value=False,
                           help="#3 — Measure ROC up to 21 trading days ago instead of today (classic academic "
                                "'12-1' momentum): very recent winners tend to reverse a little.")
        smooth = r4.toggle("Add smoothness", value=False,
                           help="#4 — 'Frog in the pan' (Da, Gurun & Warachka 2014): sign(ROC) × (share of up days − "
                                "share of down days) over the lookback. Stocks that rose on many small up days score "
                                "higher than ones that rose on a few big jumps. Added as a z-score component.")
        near_hi = r5.toggle("Add near 52-week high", value=False,
                            help="#5 — Closeness to the 52-week high (George & Hwang 2004): close ÷ highest close of "
                                 "the past 252 trading days (1.0 = at the high). Added as a z-score component.")
        st.markdown("**Exit rule** (Chandelier Exit on weekly closes, or daily close below the stock's EMA)")
        e1, e2, e3, e4, e5 = st.columns(5)
        exit_rule = e1.radio("Exit rule", ["Rank (default)", "Weekly Chandelier Exit", "Daily close < 200 EMA",
                                           "Daily close < 100 EMA"],
                             help="Rank: the usual review rule. Weekly Chandelier Exit: see the settings to the "
                                  "right. Daily close < 200 / 100 EMA: buy the top N by ROC, but only stocks whose "
                                  "close is at or above their own 200 / 100-day EMA (stocks with fewer than 200 / "
                                  "100 days of prices are skipped); then HOLD each stock until a daily close is below "
                                  "that EMA, and sell at that close. The cash waits for the next review, which fills "
                                  "empty slots the same way. The ATR settings are ignored for EMA rules; 'Sell when' "
                                  "applies to both. Uses the share-based engine.")
        ce_on = exit_rule == "Weekly Chandelier Exit"
        ema_span = 200 if "200" in exit_rule else 100 if "100" in exit_rule else 0
        e1.caption("Chandelier: buy the top N by ROC as usual, then HOLD each stock until its weekly close is below "
                   "its Chandelier line.",
                   help="Buy the top N by ROC as usual, then HOLD each stock until its weekly close is below "
                               "its Chandelier line; rank no longer matters (the 'Sell when rank falls below' rule is "
                               "ignored, as are liquidity / volatility / segment checks on holdings). The sale is at "
                               "that weekly close; the cash waits for the next review, where empty slots are filled "
                               "with the best-ranked stocks not held (skipping any whose last weekly close gave a "
                               "Chandelier exit). A holding with no price at a review (suspended / delisted) is still "
                               "sold. Weekly bars from daily data; same formula as TradingView's Chandelier Exit. "
                               "Uses the share-based engine.")
        ce_period = e2.number_input("ATR period (weeks)", 2, 100, 22, 1,
                                    help="Weeks used for the ATR and for the highest close (TradingView default 22).")
        ce_mult = e3.number_input("ATR multiplier", 0.5, 10.0, 3.0, 0.5,
                                  help="Line = highest close of the period − multiplier × ATR (TradingView default 3).")
        ce_src = e4.radio("Measure the top from", ["Highest close", "Highest high"], horizontal=True,
                          help="Highest close is TradingView's default ('Use close price for extremums').")
        ce_mode = e5.radio("Sell when", ["Chandelier only (ignore rank)", "Rank falls below the sell rank OR Chandelier"],
                           help="Chandelier only: a holding is kept whatever its rank until its weekly close is below "
                                "the line. Rank OR Chandelier: the usual review rule (sell below the sell rank, or "
                                "ineligible) still applies, and the weekly Chandelier line can also sell between "
                                "reviews, whichever comes first.")
        if world:                                   # both tools are priced off the Nifty 50
            hedge_on = inf_on = False
            h_budget = h_otm = h_skew = 0.0
            inf_peak, inf_adds = "All-time high", [0.0] * 4
        else:
            st.markdown("**Nifty 50 put hedge** (bought at each quarterly expiry: Mar / Jun / Sep / Dec)")
            h1, h2, h3, h4 = st.columns(4)
            hedge_on = h1.toggle("Buy Nifty 50 puts", value=False,
                                 help="At each quarterly Nifty expiry, buy a put expiring at the next quarterly expiry, "
                                      "on the value invested in stocks, with the premium capped at the budget below. If "
                                      "full cover costs more than the budget, only part of the value is hedged. Premium "
                                      "is paid from the portfolio; payouts go back to portfolio cash. Prices are "
                                      "Black-Scholes with India VIX + skew (no historical option prices are available); "
                                      "option trading costs and tax on option gains are ignored.")
            h_budget = h2.number_input("Max premium (% of portfolio)", 0.1, 5.0, 0.5, 0.1,
                                       help="Most that is spent on puts each quarter, as % of the portfolio value.")
            h_otm = h3.number_input("Strike: % below Nifty", 0.0, 20.0, 5.0, 1.0,
                                    help="5 = strike 5% below the Nifty 50 close on the purchase day (out of the money).")
            h_skew = h4.number_input("Skew over India VIX (vol points)", 0.0, 10.0, 2.0, 0.5,
                                     help="Implied volatility used = India VIX + this. OTM puts usually trade 1–5 points "
                                          "above VIX; a higher value means dearer puts and less cover for the same budget.")
            st.markdown("**Extra capital on Nifty 50 falls** (fresh money from outside, added at reviews)")
            i1, i2, i3, i4, i5 = st.columns(5)
            inf_on = i1.toggle("Add capital on Nifty falls", value=False,
                               help="At each scheduled review, if the Nifty 50 close is 5% / 10% / 15% / 20% or more below "
                                    "its peak, add new money from outside equal to the % of the portfolio value set for "
                                    "each level. Each level adds once per peak; a new Nifty high re-arms all levels. Levels "
                                    "passed between two reviews are all added at that review. The money is invested at the "
                                    "review (equal-weight reset: part of the reset; exits only: split equally across all "
                                    "holdings). While the market filter is in cash it waits in cash until re-entry. "
                                    "Returns (CAGR, drawdown) stay time-weighted, so new money is not counted as profit; "
                                    "the money-weighted return (XIRR) is shown separately.")
            inf_peak = i1.radio("Nifty peak", ["All-time high", "High since start date"], horizontal=False,
                                help="All-time high: the highest Nifty 50 close in the whole index history up to that day. "
                                     "High since start date: only closes from the backtest start date onwards count.")
            inf_adds = [col.number_input(f"At −{f}%: add % of portfolio", 0.0, 50.0, dflt, 0.5, key=f"inf_{f}",
                                         help=f"Added once when the Nifty 50 is {f}% or more below its peak at a review "
                                              "(0 = skip this level).")
                        for col, f, dflt in zip((i2, i3, i4, i5), (5, 10, 15, 20), (2.5, 5.0, 5.0, 5.0))]
        st.markdown("**Monthly SIP** (fresh money added at every month-end, stepped up once a year)")
        p1, p2, p3, p4 = st.columns(4)
        sip_on = p1.toggle("Add a monthly SIP", value=False,
                           help="On the last trading day of every month after the start date, add new money from "
                                "outside and invest it at that close: on a review day as part of the review "
                                "(equal-weight reset: in the reset; exits only: split equally across all holdings); "
                                "otherwise split equally across the current holdings. While the market filter has "
                                "the portfolio in cash it waits in cash until the next buy. CAGR, Sharpe and drawdown "
                                "stay time-weighted (new money is not counted as profit); the money-weighted return "
                                "(XIRR) on everything you put in is shown in the SIP section.")
        sip_amt = p2.radio("Starting SIP", ["Rs 50,000 a month", "Rs 25,000 a month"], horizontal=False,
                           help="The first year's monthly amount. It is stepped up every 12 instalments.")
        sip_step = p3.number_input("Yearly step-up (%)", 0.0, 50.0, 10.0, 1.0,
                                   help="Each year the monthly SIP rises by this %: 10% turns Rs 50,000 into Rs 55,000 "
                                        "in year 2, Rs 60,500 in year 3, and so on. 0 = flat SIP.")
        p4.caption(f"Added on top of the **Starting capital** set under tax (now Rs {capital:,.0f} lakh). Use a "
                   "smaller starting capital to see a mostly-SIP portfolio.")
        st.markdown("**Liquid fund** (profit skim and drawdown refill, checked on review days)")
        l1, l2, l3, l4, l5, l6 = st.columns(6)
        liq_on = l1.toggle("Use liquid fund", value=False,
                           help="Each time the portfolio is up the 'skim step' above the level at the last skim, move "
                                "'skim %' of that profit to a liquid fund. When the portfolio falls the 'refill step' "
                                "from the last profit booking (or its peak), move the first refill share of the liquid fund back (split equally "
                                "across holdings); at twice that fall, move the rest. Refills re-arm at the next skim. "
                                "Profit and drawdown are measured per unit (like a fund NAV), so money moving in or "
                                "out is not counted as profit or loss. With 'Restart skims from the low' on, the skim "
                                "ladder restarts at +10% from the lowest point after a fall. Refill falls are measured "
                                "from the last profit booking by default.")
        liq_low = l1.toggle("Restart skims from the low", value=True,
                            help="On: after a fall, the skim level follows the portfolio down to its lowest point, so "
                                 "profit booking starts again at +10% from that low. Off: skims wait until the "
                                 "portfolio is 10% above the last skim level (often the old high).")
        liq_step = l2.number_input("Skim step: +% gain", 1.0, 100.0, 10.0, 1.0,
                                   help="Skim when the portfolio is this % above the level at the last skim "
                                        "(start = your capital). 10 = at +10%, then +10% above that, and so on.")
        liq_frac = l3.number_input("Skim % of that profit", 1.0, 100.0, 10.0, 1.0,
                                   help="Share of the profit since the last level moved to the liquid fund. "
                                        "10 = ₹1 lakh when ₹1 cr grows to ₹1.1 cr.")
        liq_dd = l4.number_input("Refill step: −% fall", 1.0, 50.0, 10.0, 1.0,
                                 help="First refill at this fall, second at twice it (10 = at −10% and −20%), measured "
                                      "from the point chosen in 'Measure falls from'.")
        liq_ref = l4.selectbox("Measure falls from", ["Last profit booking", "Portfolio peak"],
                               help="Last profit booking (default): the falls count from the portfolio level where "
                                    "profit was last skimmed (your starting capital before the first skim); every "
                                    "new skim becomes the new reference and re-arms both refills. Portfolio peak: "
                                    "from the highest level reached, re-armed at a new peak.")
        liq_r1 = l5.number_input("First refill: % of fund", 1.0, 100.0, 50.0, 5.0,
                                 help="Share of the liquid fund moved back at the first step. The second step "
                                      "moves everything that is left.")
        liq_src = l6.selectbox("Raise the skim by", ["Selling same % of every holding", "Exit cash only"],
                               help="Selling same %: always pays the skim, trims every holding a little (books some "
                                    "profit). Exit cash only: uses cash freed by exits at that review before buying "
                                    "new entrants; any shortfall waits for a later review. Never trims winners.")
        go_ = st.form_submit_button("Run backtest", type="primary")
    if buffer < top_n:
        st.error("'Sell when rank falls below' must be at least the number of stocks held.")
        return
    if not go_ and "ran" not in st.session_state:
        st.info("Pick settings and press **Run backtest**.")
        return
    segment = {v: k for k, v in SEGMENT_LABELS.items()}[seg_label]
    method = METHODS[method_label]
    if segment != "all" and not segments_ready(method):
        return
    st.session_state["ran"] = True

    lb_days = {"3M": 63, "6M": 126, "9M": 189, "12M": 252}
    addons = {}
    if blend:
        addons["lookbacks"] = ",".join(str(lb_days[x]) for x in sorted(blend, key=lb_days.get))
    if risk_adj:
        addons["risk_adjusted"] = True
    if skip_m:
        addons["skip"] = 21
    if smooth:
        addons["smoothness"] = True
    if near_hi:
        addons["near_high"] = True
    cfg = dict(**addons, lookback=lookback, review_days=REVIEW_OPTIONS[review], top_n=top_n, buffer=buffer, cost_bps=float(cost), min_adtv_cr=float(adtv),
               start=str(start), max_vol_pctile=1 - drop / 100, vol_window=vwin, vol_freq=VOL_MEASURES[vfreq],
               segment=segment, segment_method=method)
    if drop and vol_hold:
        cfg["vol_exit"] = False
    if excluded:
        cfg["exclude"] = "|".join(sorted(excluded))
    if DATASET.get("end"):
        cfg["end"] = DATASET["end"]
    if VOLUME_FILTERS[vr_label]:
        cfg.update(vr_min=VOLUME_FILTERS[vr_label], vr_max_rank=buffer if vr_cap.startswith("Ranks") else 0)
    if mkt != "Off":
        if world:
            idx_name = DATASET["index_prefix"] + (ingest.EQUAL_WEIGHT if mkt_index == WORLD_EW_LABEL else mkt_index)
        else:
            idx_name = mkt_index.lower().replace(" ", "") + ("_long" if DATASET.get("long_index") else "")
        cfg.update(market_ema=200 if "200" in mkt else 100, market_index=idx_name,
                   market_check=mkt_check, cash_rate=cash_rate / 100,
                   **({"cash_source": "us_tbill"} if tbill else {}))
        first = ingest.load_index(idx_name).index[0]
        ema_ok = first + pd.Timedelta(days=300)                 # ~200 trading days for the EMA to settle
        if pd.Timestamp(start) < ema_ok:
            st.warning(f"{mkt_index} index data starts {first:%d %b %Y}; its {cfg['market_ema']}-day EMA is reliable from "
                       f"about {ema_ok:%b %Y}. Before that the market filter is treated as ON (stay invested).")
    stop = STOP_OPTIONS[stop_label]
    items = tuple(sorted(cfg.items()))
    if usd:
        from dataclasses import asdict
        from tax import foreign_etf
        tax_items = tuple(sorted(asdict(foreign_etf(stcg / 100, ltcg / 100, cess / 100, capital * 1e5)).items())
                          ) if tax_on else ()
    else:
        tax_items = tuple(sorted(dict(stcg_rate=stcg / 100, ltcg_rate=ltcg / 100, cess=cess / 100,
                                      capital_inr=capital * 1e5).items())) if tax_on else ()
    reinvest = REINVEST_OPTIONS[reinvest_label]
    liquid_items = tuple(sorted(dict(skim_step=liq_step / 100, skim_frac=liq_frac / 100, dd_step=liq_dd / 100,
                                     refill1=liq_r1 / 100, refill2=1.0, rate=cash_rate / 100,
                                     source="pro_rata" if liq_src.startswith("Selling") else "exit_cash",
                                     skim_from_low=liq_low,
                                     dd_from="last_skim" if liq_ref.startswith("Last") else "peak").items())) if liq_on else ()
    hedge_items = tuple(sorted(dict(budget=h_budget / 100, otm=h_otm / 100,
                                    skew=h_skew / 100).items())) if hedge_on else ()
    infuse_items = tuple(sorted(dict(
        tiers=tuple((f / 100, a / 100) for f, a in zip((5, 10, 15, 20), inf_adds) if a > 0),
        peak_from="all_time" if inf_peak.startswith("All") else "start").items())) if inf_on else ()
    ce_items = tuple(sorted(dict(period=int(ce_period), mult=float(ce_mult),
                                 use_close=ce_src.startswith("Highest close"),
                                 rank_exit=ce_mode.startswith("Rank")).items())) if ce_on else ()
    if ema_span:
        ce_items = tuple(sorted(dict(kind="ema", span=ema_span, rank_exit=ce_mode.startswith("Rank")).items()))
    ce_on = ce_on or bool(ema_span)                   # any exit-line rule (Chandelier or EMA)
    sip_rs = 50000 if sip_amt.startswith("Rs 50") else 25000
    sip_items = tuple(sorted(dict(amount=sip_rs / (capital * 1e5),
                                  step_up=sip_step / 100).items())) if sip_on else ()
    share_engine = (stop or tax_on or reinvest != "equal_weight" or liq_on or hedge_on or inf_on or ce_on
                    or sip_on)
    ref_label, tax_log, ref_trades = None, None, None
    if share_engine:
        out, rep, trades, tax_log = run_stop_cached(str(DB), items, stop, tax_items, reinvest, liquid_items,
                                                    hedge_items, infuse_items, ce_items, sip_items=sip_items)
        if sip_on:                                   # reference: everything the same, no SIP
            ref_label = "Same settings, no SIP"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, stop, tax_items, reinvest,
                                                                    liquid_items, hedge_items, infuse_items, ce_items)
        elif inf_on:                                   # reference: everything the same, no outside money
            ref_label = "Same settings, no extra capital"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, stop, tax_items, reinvest,
                                                                    liquid_items, hedge_items, (), ce_items,
                                                                    sip_items=sip_items)
        elif hedge_on:                                 # reference: everything the same, no hedge
            ref_label = "Same settings, no hedge"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, stop, tax_items, reinvest,
                                                                    liquid_items, (), (), ce_items,
                                                                    sip_items=sip_items)
        elif liq_on:                                   # reference: everything the same, no liquid fund
            ref_label = "Same settings, no liquid fund"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, stop, tax_items, reinvest,
                                                           ce_items=ce_items, sip_items=sip_items)
        elif ce_on:                                  # reference: same settings, rank exit only
            ref_label = f"Same settings, sell below rank {buffer} only"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, stop, tax_items, reinvest,
                                                                    sip_items=sip_items)
        elif tax_on:                                 # reference: same settings (and stop) before tax
            ref_label = "Same settings, before tax"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, stop, (), reinvest,
                                                                    sip_items=sip_items)
        elif stop:                                   # reference: same settings without the stop
            ref_label = "Same settings, no stop"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, 0.0, (), reinvest,
                                                                    sip_items=sip_items)
        elif reinvest == "profit_spread":           # reference: same settings, exits only
            ref_label = "Same settings, exits only"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, 0.0, (), "exits_only",
                                                                    sip_items=sip_items)
        else:                                        # reference: same settings, equal-weight reset
            ref_label = "Same settings, equal-weight reset"
            nostop_out, nostop_rep, ref_trades, _ = run_stop_cached(str(DB), items, 0.0, (), "equal_weight",
                                                                    sip_items=sip_items)
    else:
        out, rep = run_cached(str(DB), items)
    base_out, base_rep = run_cached(str(DB), tuple(sorted({**DATASET.get("base", {}), "cost_bps": float(cost),
                                                           "start": str(start),
                                                           **({"end": DATASET["end"]} if DATASET.get("end") else {})
                                                           }.items())))

    st.subheader("Your settings")
    stat_tiles(rep["strategy_net"], base_rep["strategy_net"], rep["rs_1cr_becomes_cr"]["strategy_net"],
               base_rep["rs_1cr_becomes_cr"]["strategy_net"], rep["avg_annual_turnover_x"], "default rules")
    st.caption(f"Deltas compare with the default rules ({base_rules_text()}) at {cost} bps. Period {rep['period']['start']} "
               f"to {rep['period']['end']}."
               + ("" if segment == "all" else f" Segment: {seg_label} ({method_label}); buy & hold and the "
                  "equal-weight benchmark use the same segment."))
    if stop:
        st.info(f"Stop-loss {stop:.0%}: {int((trades['exit_reason'] == 'stop').sum())} stop exits "
                f"({int((trades['stop_fill'] == 'gap at open').sum())} filled at a gap-down open) out of "
                f"{len(trades)} trades."
                + ("" if tax_on else " **Same settings, no stop** uses the same share-based engine, so the gap "
                   "between those two lines is the stop's effect."))
    if ce_on:
        reason = f"close < EMA {ema_span}" if ema_span else "chandelier exit"
        name = f"{ema_span} EMA exit" if ema_span else "Chandelier Exit"
        ce_n = int((trades["exit_reason"] == reason).sum())
        still = int(trades["exit_reason"].astype(str).str.startswith("OPEN").sum())
        held = pd.to_datetime(trades["sell_date"]) - pd.to_datetime(trades["buy_date"])
        n_rank = int(trades["exit_reason"].astype(str).str.startswith("rank").sum())
        st.info((f"{name} (daily close below the stock's {ema_span}-day EMA; entries only above it"
                 if ema_span else f"Chandelier Exit ({int(ce_period)} weeks, {ce_mult:g} × ATR, weekly close")
                + (f", plus sell below rank {buffer}" if ce_mode.startswith("Rank") else ", rank ignored")
                + f"): {ce_n} {name} sells, {n_rank} rank exits "
                f"out of {len(trades)} trades ({still} still held). Closed trades were held "
                f"{held.dt.days.median():.0f} days (median). **{ref_label}** is the same run selling by rank "
                f"only, so the gap between those two lines is the {name}'s effect.")
    if share_engine:
        trade_section(trades, ref_trades, ref_label or "", rep["period"]["start"],
                      f"{ema_span} EMA exit" if ema_span else "This strategy")
    if reinvest in ("exits_only", "profit_spread") and rep.get("max_stock_weight") is not None:
        st.caption(f"Reinvestment: {'exits only' if reinvest == 'exits_only' else 'spread exit profit'} (winners never "
                   f"trimmed). Largest single-stock weight reached: **{rep['max_stock_weight']:.0%}** of the portfolio "
                   f"(it starts at {1 / top_n:.0%}).")
    if reinvest == "profit_spread" and "spread_log" in rep:
        sl = rep["spread_log"]
        n_prof = int((sl["spread"] > 0).sum()) if len(sl) else 0
        st.info(f"Spread exit profit: the exits made a net profit at **{n_prof} of {len(sl)} reviews**; "
                f"{float(sl['spread'].sum()) if len(sl) else 0:.2f} cr in total (per Rs 1 cr) was split across all "
                f"holdings instead of going to the new entrants. At the other reviews the rule works like exits only."
                + (" **Same settings, exits only** is the identical run with exits only, so the gap between those "
                   "lines is the rule's effect." if ref_label == "Same settings, exits only" else ""))
        with st.expander(f"Profit spread by review ({len(sl)})"):
            st.caption("capital_out = money put into the exited positions (top-ups included); proceeds = sale value "
                       "after costs; net_pnl = proceeds − capital_out; spread = profit split across all holdings "
                       "(per_holding each). Amounts per Rs 1 cr of starting capital.")
            st.dataframe(sl.round(4), width="stretch", hide_index=True)
            st.download_button("Download profit spread log (CSV)", sl.to_csv(index=False), "profit_spread_log.csv")
    if tax_on and tax_log is not None:
        paid = float(tax_log["tax"].sum())
        drag = (nostop_rep["strategy_net"]["CAGR"] - rep["strategy_net"]["CAGR"]) * 100
        st.info(f"Capital gains tax: Rs {paid * capital / 100:,.2f} cr paid over the period on Rs {capital:,.0f} lakh "
                f"starting capital ({paid:.2f} cr per Rs 1 cr), costing **{drag:.1f} points of CAGR**. "
                "**Same settings, before tax** is the identical run without tax. Buy & hold and the equal-weight "
                "benchmark are shown before tax (they would pay LTCG only when sold).")
    if DATASET.get("usd"):
        pre_out = run_stop_cached(str(DB), items, stop, (), reinvest, liquid_items, hedge_items, infuse_items,
                                  ce_items, sip_items=sip_items)[0] if tax_on else out
        inr_section(out, pre_out, tax_on, stcg)
    r = pd.DataFrame({"Your settings": out["net"], "Default rules": base_out["net"],
                      "Buy & hold": out["buy_hold"], "Equal-weight benchmark": out["bench"]})
    colors = {"Your settings": SLOTS[0], "Default rules": SLOTS[2], "Buy & hold": SLOTS[1],
              "Equal-weight benchmark": MUTED}
    rows = {"Your settings": rep["strategy_net"], "Default rules": base_rep["strategy_net"],
            "Buy & hold": rep["buy_and_hold"], "Equal-weight benchmark": rep["benchmark_equal_weight"]}
    lines = ["Your settings", "Default rules"]
    if ref_label:
        r.insert(1, ref_label, nostop_out["net"])
        colors[ref_label] = SLOTS[3]
        rows = {"Your settings": rows["Your settings"], ref_label: nostop_rep["strategy_net"],
                **{k: v for k, v in rows.items() if k != "Your settings"}}
        lines.insert(1, ref_label)
    eq = equity(r)
    show(growth_chart(eq, colors, {"Equal-weight benchmark": "dash"}))
    show(drawdown_chart(drawdown(eq[lines]), colors))
    tbl = pd.DataFrame(rows).T
    tbl[["CAGR", "Vol", "MaxDD"]] *= 100
    st.dataframe(tbl.round(2).rename(columns={"CAGR": "CAGR %", "Vol": "Vol %", "MaxDD": "MaxDD %"}),
                 width="stretch")
    if tax_on and tax_log is not None:
        with st.expander("Tax by financial year (Rs crore per Rs 1 cr starting capital)"):
            st.dataframe(tax_log.round(3), width="stretch", hide_index=True)
            st.download_button("Download tax log (CSV)", tax_log.to_csv(index=False), "tax_by_year.csv")
    if liq_on and "liquid_log" in rep:
        lg, bal = rep["liquid_log"], rep["liquid_balance"]
        skims = lg[lg.event.str.startswith("skim paid")]
        refs = lg[lg.event.str.startswith("refill")]
        st.subheader("Liquid fund")
        k = st.columns(4)
        k[0].metric("Profit skims", len(skims), f"{skims['amount'].sum():.2f} cr moved out (per Rs 1 cr)",
                    delta_color="off")
        k[1].metric("Refills", len(refs), f"{refs['amount'].sum():.2f} cr moved back", delta_color="off")
        k[2].metric("Liquid fund at the end", f"{bal.iloc[-1]:.2f} cr", f"{rep['liquid_share_end']:.0%} of all money",
                    delta_color="off")
        k[3].metric("Interest earned in the fund", f"{rep['liquid_interest']:.2f} cr")
        st.caption("Amounts are in Rs crore per Rs 1 crore of starting capital, from the start of the simulation. "
                   "Each refill happens once per profit booking (re-armed at the next skim, or at a new peak if falls are "
                   "measured from the peak) and only when stocks are held.")
        fig = go.Figure(go.Scatter(x=bal.index, y=bal.values, mode="lines", name="Liquid fund", fill="tozeroy",
                                   line=dict(color=SLOTS[1], width=2), hovertemplate="%{y:.2f} cr"))
        show(style(fig, 260, "Liquid fund (Rs cr per Rs 1 cr)"))
        with st.expander(f"Liquid fund events ({len(lg)})"):
            st.dataframe(lg.round(4), width="stretch", hide_index=True)
            st.download_button("Download liquid fund events (CSV)", lg.to_csv(index=False), "liquid_fund_events.csv")
    if hedge_on and "hedge_log" in rep:
        hl = rep["hedge_log"]
        buys, exps = hl[hl["event"] == "buy"], hl[hl["event"] == "expiry"]
        paid, got = -buys["cash_flow"].sum(), exps["cash_flow"].sum()
        st.subheader("Nifty 50 put hedge")
        k = st.columns(4)
        k[0].metric("Puts bought", len(buys), f"{int((exps['cash_flow'] > 0).sum())} paid out", delta_color="off")
        k[1].metric("Average cover", f"{buys['cover_pct'].mean():.0f}% of invested value",
                    f"full cover in {int((buys['cover_pct'] >= 99.9).sum())} quarters", delta_color="off")
        k[2].metric("Premium paid", f"{paid:.2f} cr", f"payouts {got:.2f} cr", delta_color="off")
        hedge_ref = nostop_rep if ref_label == "Same settings, no hedge" else run_stop_cached(
            str(DB), items, stop, tax_items, reinvest, liquid_items, (), infuse_items, ce_items,
            sip_items=sip_items)[1]   # same run, no puts
        k[3].metric("Effect on CAGR", f"{(rep['strategy_net']['CAGR'] - hedge_ref['strategy_net']['CAGR']) * 100:+.1f} pts",
                    f"MaxDD {(rep['strategy_net']['MaxDD'] - hedge_ref['strategy_net']['MaxDD']) * 100:+.1f} pts",
                    delta_color="off")
        st.caption("Amounts in Rs crore per Rs 1 crore of starting capital. **Same settings, no hedge** is the identical "
                   "run without puts, so the gap between those lines is the hedge's effect. Premiums are model prices "
                   "(Black-Scholes, India VIX + skew; realised Nifty volatility before Mar 2008), not traded prices; "
                   "real OTM puts can cost more, so try a higher skew to test that.")
        fig = go.Figure(go.Bar(x=buys["date"], y=buys["cover_pct"], marker_color=SLOTS[1], name="Cover",
                               hovertemplate="%{x}: %{y:.0f}% covered<extra></extra>"))
        show(style(fig, 240, "Share of invested value hedged each quarter (%)"))
        with st.expander(f"Hedge events ({len(hl)})"):
            st.caption("buy rows: iv_pct = volatility used, put_pct_of_nifty = premium per Re 1 hedged, cover_pct = "
                       "share of invested value hedged, premium_pct = premium as % of the portfolio. expiry rows: "
                       "payout_pct = payout as % of that quarter's premium. cash_flow in Rs crore per Rs 1 cr.")
            st.dataframe(hl.round(4), width="stretch", hide_index=True)
            st.download_button("Download hedge events (CSV)", hl.to_csv(index=False), "put_hedge_events.csv")
    if inf_on and not sip_on and "infusion" in rep:   # with a SIP on, the SIP section shows the money view
        infusion_section(rep["infusion"], nostop_rep, cash_rate)
    if sip_on and "sip" in rep:
        sip_section(rep["sip"], nostop_rep, capital, sip_rs, sip_step)
    if share_engine:
        with st.expander("Trade log"):
            plain = not (set(addons) - {"skip"})
            trades = trades.rename(columns={"entry_3m_return_pct": f"entry_ROC_{lookback}d_%" if plain
                                            else "entry_rank_score_x100"})
            if not plain:
                st.caption("entry_rank_score_x100 = the blended ranking score (average z-score × 100), not a return.")
            st.dataframe(trades, width="stretch", hide_index=True)
            st.download_button("Download trades (CSV)", trades.to_csv(index=False), "trades_stoploss.csv")
    with st.expander("Settings used"):
        st.json(rep["config"])


def inr_section(out: pd.DataFrame, pre_out: pd.DataFrame, tax_on: bool, slab: float):
    """US-dollar results seen by an Indian investor: CAGR in dollars and in rupees, before and after tax."""
    db = str(DB)
    rate = inr_rate(db).reindex(out.index)
    years = (out.index[-1] - out.index[0]).days / 365.25
    prev = inr_rate(db).shift(1).reindex(out.index).iloc[0]
    fall = (rate.iloc[-1] / prev) ** (1 / years) - 1
    series = {"Strategy, US dollars, before tax": pre_out["net"],
              "Strategy, rupees, before tax": to_inr(pre_out["net"], db)}
    if tax_on:
        series["Strategy, rupees, after Indian tax"] = to_inr(out["net"], db)
    series["Buy & hold, US dollars"] = out["buy_hold"]
    series["Buy & hold, rupees"] = to_inr(out["buy_hold"], db)
    stats = {k: bt.stats(v) | {"end": float((1 + v.fillna(0.0)).prod())} for k, v in series.items()}
    st.subheader("In rupees (Indian investor buying US-listed ETFs)")
    last = "Strategy, rupees, after Indian tax" if tax_on else "Strategy, rupees, before tax"
    k = st.columns(5)
    k[0].metric("USD CAGR (before tax)", f"{stats['Strategy, US dollars, before tax']['CAGR']:.1%}")
    k[1].metric("INR CAGR (before tax)", f"{stats['Strategy, rupees, before tax']['CAGR']:.1%}",
                f"{(stats['Strategy, rupees, before tax']['CAGR'] - stats['Strategy, US dollars, before tax']['CAGR']) * 100:+.1f} pts from the rupee",
                delta_color="off")
    if tax_on:
        k[2].metric("INR CAGR after tax", f"{stats[last]['CAGR']:.1%}",
                    f"{(stats[last]['CAGR'] - stats['Strategy, rupees, before tax']['CAGR']) * 100:+.1f} pts tax",
                    delta_color="off")
    else:
        k[2].metric("INR CAGR after tax", "–", "turn on 'Indian tax on foreign ETFs'", delta_color="off")
    k[3].metric("Rs 1 cr becomes (INR)", f"{stats[last]['end']:.2f} cr", "after tax" if tax_on else "before tax",
                delta_color="off")
    k[4].metric("Rupee fall a year", f"{fall:.2%}", f"Rs {prev:.2f} → {rate.iloc[-1]:.2f} per $", delta_color="off")
    tbl = pd.DataFrame({k: {"CAGR %": v["CAGR"] * 100, "Max drawdown %": v["MaxDD"] * 100,
                            "Sharpe": v["Sharpe(rf=0)"], "Rs 1 cr becomes (cr)": v["end"]} for k, v in stats.items()}).T
    st.dataframe(tbl.round(2), width="stretch")
    yr = pd.DataFrame({k: (1 + v.fillna(0.0)).groupby(v.index.year).prod() - 1 for k, v in series.items()
                       if not k.startswith("Buy")}) * 100
    ye = rate.groupby(rate.index.year).last()
    yr["USD/INR change"] = (ye / ye.shift(1).fillna(prev) - 1) * 100
    with st.expander("Year by year: US dollars vs rupees"):
        st.dataframe(yr.round(1), width="stretch")
    st.caption("Rupee value = the dollar portfolio x that day's USD/INR (Yahoo INR=X). Before tax, the rupee return "
               "is (1 + dollar return) x (1 + rupee fall) − 1."
               + (f" After tax: each sale's gain is worked out in rupees (FIFO lots, cost at the buy day's rate), "
                  f"short-term (≤ 24 months) at {slab:g}% + cess, long-term at the LTCG rate, losses set off and "
                  "carried forward, and the tax for each financial year is paid from the portfolio, so less is "
                  "reinvested. Tax on gains still unsold at the end is not deducted." if tax_on else "")
               + " TCS under LRS (20% above Rs 10 lakh a year) is an advance tax you get back, so it is not "
                 "modelled. Buy & hold is before tax.")


def infusion_section(inf: dict, ref_rep: dict, cash_rate: float):
    """Results of the extra-capital rule: money put in vs money at the end, XIRR, and the additions."""
    lg, money, put_in = inf["log"], inf["money"], inf["put_in"]
    ref_end = ref_rep["rs_1cr_becomes_cr"]["strategy_net"]
    st.subheader("Extra capital on Nifty 50 falls")
    k = st.columns(4)
    k[0].metric("Additions", inf["n"], f"{inf['added']:.2f} cr added (per Rs 1 cr start)", delta_color="off")
    k[1].metric("Money put in", f"{1 + inf['added']:.2f} cr", f"ends at {inf['end']:.2f} cr", delta_color="off")
    k[2].metric("Profit", f"{inf['end'] - 1 - inf['added']:.2f} cr",
                f"{inf['end'] - 1 - inf['added'] - (ref_end - 1):+.2f} cr vs no extra capital", delta_color="off")
    k[3].metric("XIRR (money-weighted)", f"{inf['xirr'] * 100:.1f}%",
                f"{(inf['xirr'] - ref_rep['strategy_net']['CAGR']) * 100:+.1f} pts vs CAGR without extra capital",
                delta_color="off")
    st.caption("Amounts in Rs crore per Rs 1 crore invested on the start date. **XIRR** is the annual return on all the "
               "money put in, counting when each addition arrived; compare it with the CAGR of **Same settings, no "
               "extra capital** to see whether adding on Nifty falls earned more per rupee than staying put. CAGR, Sharpe "
               "and drawdown in the table above are time-weighted (new money is not counted as profit), so with the "
               "equal-weight reset they barely change. "
               f"The extra money is assumed to be available from outside; it earns nothing before it is added "
               f"(a liquid fund at {cash_rate:.1f}% would make waiting money worth a little more).")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=money.index, y=money.values, mode="lines", name="Money (with additions)",
                             line=dict(color=SLOTS[0], width=2), hovertemplate="%{y:.2f} cr"))
    fig.add_trace(go.Scatter(x=put_in.index, y=put_in.values, mode="lines", name="Capital put in", line_shape="hv",
                             line=dict(color=MUTED, width=2, dash="dash"), hovertemplate="%{y:.2f} cr"))
    if len(lg):
        dts = pd.to_datetime(lg["date"])
        fig.add_trace(go.Scatter(x=dts, y=money.reindex(dts).values, mode="markers", name="Addition",
                                 marker=dict(color=SLOTS[1], size=8),
                                 customdata=lg[["fall_pct", "added_pct", "amount"]].values,
                                 hovertemplate="Nifty −%{customdata[0]:.1f}% from peak: added %{customdata[1]:.1f}% "
                                               "= %{customdata[2]:.3f} cr<extra></extra>"))
    show(style(fig, 300, "Rs crore (Rs 1 cr at the start)"))
    with st.expander(f"Additions ({len(lg)})"):
        st.caption("nifty / peak = Nifty 50 close at the review and the peak it is measured from; tiers = fall levels "
                   "that fired at that review; added_pct = % of the portfolio value before the addition; "
                   "portfolio_before and amount in Rs crore per Rs 1 cr start.")
        st.dataframe(lg.round(4), width="stretch", hide_index=True)
        st.download_button("Download additions (CSV)", lg.to_csv(index=False), "capital_additions.csv")



def rs(lakh: float) -> str:
    """Rupee amount given in lakh, written in lakh below Rs 1 crore and in crore above."""
    return f"Rs {lakh / 100:,.2f} cr" if abs(lakh) >= 100 else f"Rs {lakh:,.1f} lakh"


def sip_section(sip: dict, ref_rep: dict, capital: float, sip_rs: int, step_pct: float):
    """Results of the monthly SIP in rupees: money put in vs value at the end, XIRR, a year-by-year table and the
    instalments. capital = starting capital in Rs lakh; the engine's units are 'per Rs 1 cr start'."""
    lg, money, put_in = sip["sip_log"], sip["money"], sip["put_in"]
    k = capital                                          # Rs lakh per engine unit (Rs 1 cr start -> capital lakh)
    put, end = float(put_in.iloc[-1]) * k, sip["end"] * k
    ref_end = ref_rep["rs_1cr_becomes_cr"]["strategy_net"] * k
    sip_total = float(lg["amount"].sum()) * k if len(lg) else 0.0
    last_m = float(lg["amount"].iloc[-1]) * k * 1e5 if len(lg) else 0.0
    st.subheader("Monthly SIP")
    c = st.columns(5)
    c[0].metric("SIP instalments", f"{len(lg)}", f"now Rs {last_m:,.0f} a month", delta_color="off")
    c[1].metric("Money put in", rs(put), f"{rs(capital)} start + {rs(sip_total)} SIP", delta_color="off")
    c[2].metric("Value at the end", rs(end), f"{end / put:.1f}x the money put in" if put else None, delta_color="off")
    c[3].metric("Profit", rs(end - put), f"{rs(end - put - (ref_end - capital))} more than without SIP",
                delta_color="off")
    c[4].metric("XIRR (money-weighted)", f"{sip['xirr'] * 100:.1f}%",
                f"{(sip['xirr'] - ref_rep['strategy_net']['CAGR']) * 100:+.1f} pts vs CAGR without SIP",
                delta_color="off")
    st.caption(f"SIP of Rs {sip_rs:,} a month from the first month-end after the start, raised {step_pct:g}% every "
               f"12 instalments, on top of {rs(capital)} invested at the start. **XIRR** is the yearly return on all "
               "the money put in, counting when each rupee arrived; later SIPs have had less time to grow, so it "
               "usually differs from the CAGR. CAGR, Sharpe and drawdown above are time-weighted (new money is not "
               "counted as profit). **Same settings, no SIP** ends at " + rs(ref_end) + ".")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=money.index, y=money.values * k, mode="lines", name="Portfolio value",
                             line=dict(color=SLOTS[0], width=2), hovertemplate="Rs %{y:,.1f} lakh"))
    fig.add_trace(go.Scatter(x=put_in.index, y=put_in.values * k, mode="lines", name="Money put in", line_shape="hv",
                             line=dict(color=MUTED, width=2, dash="dash"), hovertemplate="Rs %{y:,.1f} lakh"))
    show(style(fig, 320, "Rs lakh"))
    if len(lg):
        yr = pd.DataFrame({"date": pd.to_datetime(lg["date"]), "amount": lg["amount"] * k * 1e5})
        by = yr.groupby(yr["date"].dt.year).agg(instalments=("amount", "size"), monthly_sip_rs=("amount", "last"),
                                               sip_added_rs=("amount", "sum"))
        ye = money.groupby(money.index.year).last() * k * 1e5
        pi = put_in.groupby(put_in.index.year).last() * k * 1e5
        by = by.reindex(ye.index).fillna(0)
        by["money_put_in_so_far_rs"], by["value_at_year_end_rs"] = pi, ye
        by["gain_rs"] = by["value_at_year_end_rs"] - by["money_put_in_so_far_rs"]
        by = by.astype({"instalments": int}).round(0)
        with st.expander("SIP year by year"):
            st.dataframe(by.rename_axis("year").reset_index(), width="stretch", hide_index=True)
        with st.expander(f"SIP instalments ({len(lg)})"):
            st.caption("amount and portfolio_before in Rs; invested = how the instalment was put to work.")
            out = lg.assign(amount=(lg["amount"] * k * 1e5).round(0),
                            portfolio_before=(lg["portfolio_before"] * k * 1e5).round(0))
            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("Download SIP instalments (CSV)", out.to_csv(index=False), "sip_instalments.csv")

@st.cache_data(show_spinner="Building the trade file (re-running the combination) ...")
def trade_file_cached(db: str, run: str, vdef: str, reinvest: str):
    """Detailed trades, summary and yearly table for one grid combination (trade_report.detailed)."""
    import trade_report
    return trade_report.detailed(db, run, vdef, reinvest=reinvest)


def page_combinations():
    """Every grid combination with robustness columns (grid_report.py), the recommendation, filters and exports."""
    st.title("All combinations")
    gd = grid_pick("ac_dir")
    g = RES / gd
    df = load(f"{gd}/all_combinations.csv")
    if df is None:
        st.info("No combination report for this dataset. It is built for the Nifty 250 dataset by "
                "`DATASET=nifty250tv ./run_all.sh`, or run `python grid.py` then `python grid_report.py` "
                "(about 8 minutes).")
        return
    bench = load(f"{gd}/benchmarks.csv")
    hi_col = next((c for c in df.columns if c.startswith("CAGR_at_") and c.endswith("bps_%")), None)
    rule = ("exits only: winners are never trimmed; cash from exits (rank, stop, market filter) buys the new entrants"
            if df.get("reinvest", pd.Series(["equal_weight"])).iloc[0] == "exits_only"
            else "all holdings reset to equal weight at each review")
    st.caption(f"{len(df)} combinations of lookback × review period × stop-loss × volatility filter × market filter, "
               "same period, 12 bps per side. Rank = mean Sharpe over 5 review schedules (robust to which days the "
               f"reviews fall on). Reinvestment: {rule}. Volatility filter: drop the 10% most volatile by "
               f"{VOL_DEF_LABEL.get(vol_def(df))}.")

    rec = g / "recommendation.md"
    if rec.exists():
        best = df.sort_values("score_rank").iloc[0]
        c = st.columns(6)
        c[0].metric("Rank 1", best["run"])
        c[1].metric("CAGR", f"{best['CAGR_%']:.1f}%",
                    f"{best['CAGR_min_schedules_%']:.1f}–{best['CAGR_max_schedules_%']:.1f}% across schedules",
                    delta_color="off")
        c[2].metric("Sharpe", f"{best['Sharpe']:.2f}")
        c[3].metric("Max drawdown", f"{best['MaxDD_%']:.1f}%")
        c[4].metric("Rs 1 cr becomes", f"{best['1cr_becomes_cr']:.1f} cr")
        if "CAGR_after_tax_%" in best:
            c[5].metric("After tax", f"{best['CAGR_after_tax_%']:.1f}% CAGR",
                        f"Rs 1 cr -> {best['1cr_after_tax_cr']:.1f} cr", delta_color="off")
        with st.expander("Recommendation for live trading and caveats", expanded=True):
            st.text(rec.read_text())

    st.subheader("Filter")
    dims = {"lookback": ["3M", "6M", "9M", "12M"], "review_days": [15, 30, 45], "stop_loss": ["none", "20%", "25%"],
            "vol_filter": ["without", "with"], "market_filter": ["none", "nifty50_200ema"]}
    cols = st.columns(5)
    picks = {d: cols[i].multiselect(d.replace("_", " ").capitalize(), v, default=v, key=f"ac_{d}")
             for i, (d, v) in enumerate(dims.items())}
    c1, c2, c3, c4 = st.columns(4)
    max_dd = c1.slider("Max drawdown no worse than (%)", -80, 0, -80, 1, key="ac_dd")
    min_cagr = c2.slider("Min CAGR (%)", 0.0, 30.0, 0.0, 0.5, key="ac_cagr")
    sort_opts = ["score_rank", "CAGR_%", "CAGR_after_tax_%", "Sharpe", "Sharpe_after_tax", "MaxDD_%",
                 "CAGR_mean_schedules_%", "Calmar", "worst_year_%"]
    sort_by = c3.selectbox("Sort by", [c for c in sort_opts if c in df], key="ac_sort")
    top = c4.number_input("Show top N (0 = all)", 0, len(df), 0, key="ac_top")
    f = df.copy()
    for d, v in picks.items():
        f = f[f[d].isin(v)]
    f = f[(f["MaxDD_%"] >= max_dd) & (f["CAGR_%"] >= min_cagr)]
    f = f.sort_values(sort_by, ascending=sort_by == "score_rank")
    if top:
        f = f.head(int(top))

    st.markdown(f"**{len(f)} of {len(df)} combinations**")
    if "CAGR_after_tax_%" in f:
        st.caption("*_after_tax columns: the same run paying Indian capital gains tax each financial year (STCG 20%, "
                   "LTCG 12.5% above Rs 1.25 lakh, 4% cess, FIFO lots, loss set-off and carry-forward), so less is "
                   "reinvested. tax_paid_cr = total tax per Rs 1 cr; tax_drag_pts = CAGR lost to tax.")
    pct = {c: st.column_config.NumberColumn(c, format="%.1f%%") for c in f.columns if c.endswith("_%")}
    st.dataframe(f, width="stretch", hide_index=True, height=480, column_config={
        **pct, "run": st.column_config.TextColumn("run", pinned=True),
        "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
        "Sharpe_mean_schedules": st.column_config.NumberColumn("Sharpe_mean_schedules", format="%.2f")})

    st.subheader("Export")
    e = st.columns(5)
    e[0].download_button("Filtered rows (CSV)", f.to_csv(index=False), f"combinations_filtered_{gd}.csv", "text/csv",
                         type="primary", width="stretch")
    e[1].download_button("All 144 combinations (CSV)", df.to_csv(index=False), f"all_combinations_{gd}.csv", "text/csv",
                         width="stretch")
    by = load(f"{gd}/by_setting.csv")
    if by is not None:
        e[2].download_button("Average by setting (CSV)", by.to_csv(index=False), f"by_setting_{gd}.csv", "text/csv",
                             width="stretch")
    if (g / "report.html").exists():
        e[3].download_button("Interactive report (HTML)", (g / "report.html").read_bytes(), f"momentum_grid_report_{gd}.html",
                             "text/html", width="stretch")
    if rec.exists():
        e[4].download_button("Recommendation (text)", rec.read_text(), f"recommendation_{gd}.md", "text/markdown",
                             width="stretch")
    st.caption("The HTML report works offline: open it in any browser to filter and sort without the dashboard.")

    st.subheader("Detailed trade file (for checking on TradingView charts)")
    st.caption("Every trade of one combination: stock, TradingView symbol, entry and exit date and close, shares, Rs "
               "invested (Rs 1 cr start), return %, Rs profit, exit reason, rank and volatility at entry, plus a summary "
               "(CAGR, win rate, reconciliation) and year-end values. Formulas: docs/volatility_formula.md.")
    t1, t2 = st.columns([2, 1])
    runs = list(df.sort_values("score_rank")["run"])
    rec_run = "12M_45d_nostop_vol_mkt"
    pick_run = t1.selectbox("Combination", runs, key="ac_trade_run",
                            index=runs.index(rec_run) if rec_run in runs else 0,
                            format_func=lambda r: r + ("  (recommended)" if r == rec_run else ""),
                            help="Sorted by rank. Default = the recommended combination (12M, 45 days, no stop, "
                                 "vol filter, market filter).")
    if t2.button("Build trade file", key="ac_trade_go", width="stretch"):
        st.session_state["ac_trade_built"] = pick_run
    if st.session_state.get("ac_trade_built") == pick_run:
        trades, tsum, tyear = trade_file_cached(str(DB), pick_run, vol_def(df),
                                                df["reinvest"].iloc[0] if "reinvest" in df else "exits_only")
        k = st.columns(4)
        sd = dict(zip(tsum["item"], tsum["value"]))
        k[0].metric("CAGR", f"{float(sd['CAGR_%']):.1f}%")
        k[1].metric("Trades", f"{sd['trades_total']}", f"{sd['trades_open']} still open", delta_color="off")
        k[2].metric("Win rate (closed)", f"{float(sd['win_rate_%_closed']):.0f}%")
        k[3].metric("Rs 1 cr becomes", f"{float(sd['final_value_rs']) / 1e7:.2f} cr")
        d1, d2, d3 = st.columns(3)
        d1.download_button("Trades (CSV)", trades.to_csv(index=False), f"trades_{pick_run}.csv", "text/csv",
                           type="primary", width="stretch")
        d2.download_button("Summary (CSV)", tsum.to_csv(index=False), f"summary_{pick_run}.csv", "text/csv",
                           width="stretch")
        d3.download_button("Year-end values (CSV)", tyear.to_csv(index=False), f"yearly_{pick_run}.csv", "text/csv",
                           width="stretch")
        st.dataframe(trades, width="stretch", hide_index=True, height=360)

    if not f.empty and len(f) <= 12:
        after = (g / "daily_returns_after_tax.csv").exists() and st.toggle(
            "Show growth after tax", key="ac_after_tax")
        r = daily(f"{gd}/daily_returns_after_tax.csv" if after else f"{gd}/daily_returns.csv")
        if r is not None and after:                         # benchmarks live in the pre-tax file
            pre = daily(f"{gd}/daily_returns.csv")
            r = r.join(pre[[c for c in ("equal_weight_universe", "nifty50_price_index") if c in pre]])
        if r is not None:
            st.subheader("Growth of Rs 1 cr (filtered rows" + (", after tax; benchmarks before tax)" if after else ")"))
            bcols = [c for c in ("equal_weight_universe", "nifty50_price_index") if c in r]
            names = list(f["run"])
            colors = {n: SLOTS[i % len(SLOTS)] for i, n in enumerate(names)}
            colors.update({b: MUTED for b in bcols})
            show(growth_chart(equity(r[names + bcols]), colors, {b: "dash" for b in bcols}, height=420))
    elif len(f) > 12:
        st.caption("Narrow the filter to 12 rows or fewer to see their growth curves.")

    if by is not None:
        st.subheader("Average effect of each setting")
        st.dataframe(by, width="stretch", hide_index=True)
    if bench is not None:
        st.subheader("Benchmarks (same period)")
        st.dataframe(bench, width="stretch", hide_index=True)


# ---------------------------------------------------------------- volatility mapping (TradingView vs backtest)

VM_RATIO = float(np.sqrt(252) / (2 * np.sqrt(2 / np.pi)))      # 9.95: random-walk link, annualised std / mean range


@st.cache_data(show_spinner="Computing both volatility measures for every month-end ...")
def vol_panels(db: str, lookback: int, std_window: int):
    """Month-end values per stock: backtest volatility (annualised std %), TradingView Volatility 1M (%), ROC %, ADTV."""
    px, to = panel(db)
    high, low = high_low_panel(db)
    cfg = bt.Cfg(lookback=lookback, max_vol_pctile=0.9, vol_window=std_window, vol_freq="daily")
    px_f, sig, adtv, std = bt.signals(px, to, cfg)
    tv = bt.tv_volatility(high, low, 30)
    me = bt.month_ends(px.index)
    me = me[me >= px.index[lookback]]
    pick = lambda f: f.reindex(me)
    return {"std": pick(std) * 100, "tv": pick(tv), "roc": pick(sig) * 100, "adtv": pick(adtv),
            "priced": pick(px).notna()}


def vol_snapshot(P: dict, d, drop: float, min_adtv: float) -> pd.DataFrame:
    """One review date: liquid stocks with both measures, percentiles, and which filter drops them."""
    ok = P["priced"].loc[d] & (P["adtv"].loc[d] >= min_adtv) & P["std"].loc[d].notna() & P["tv"].loc[d].notna() \
        & P["roc"].loc[d].notna()
    df = pd.DataFrame({"std": P["std"].loc[d][ok], "tv": P["tv"].loc[d][ok], "roc": P["roc"].loc[d][ok]})
    q = 1 - drop / 100
    cut_std, cut_tv = df["std"].quantile(q), df["tv"].quantile(q)
    df["drop_std"], df["drop_tv"] = df["std"] > cut_std, df["tv"] > cut_tv
    df["pct_std"] = df["std"].rank(pct=True) * 100
    df["pct_tv"] = df["tv"].rank(pct=True) * 100
    df["mom_rank"] = df["roc"].rank(ascending=False, method="first").astype(int)
    df["group"] = np.select([df.drop_std & df.drop_tv, df.drop_std, df.drop_tv],
                            ["Dropped by both", "Dropped only by backtest std", "Dropped only by TradingView 1M"],
                            "Kept by both")
    df.attrs.update(cut_std=cut_std, cut_tv=cut_tv)
    return df.sort_values("mom_rank")


VM_COLORS = {"Dropped by both": SLOTS[0], "Dropped only by backtest std": SLOTS[1],
             "Dropped only by TradingView 1M": SLOTS[2], "Kept by both": MUTED}


def page_vol_mapping():
    """Side-by-side mapping of the backtest volatility measure and TradingView's screener 'Volatility 1M'."""
    st.title("Volatility: TradingView 1M vs backtest")
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    st.caption("The volatility filter drops the most volatile X% of liquid stocks before ranking by momentum. "
               "This page puts the two ways of measuring volatility next to each other, stock by stock.")
    st.markdown(f"""
| | **Backtest (default)** | **TradingView screener "Volatility 1M"** |
|---|---|---|
| What it measures | how much the **closing price** moves from one day to the next | how wide **each day's trading range** is |
| Formula | standard deviation of daily close-to-close returns × √252 | average of (High − Low) / Low × 100 over the days in the window |
| Window | last 63 **trading** days (≈ 3 months) | last 30 **calendar** days (≈ 21 trading days) |
| Overnight gaps (open vs previous close) | counted | not counted |
| Units | % a year (annualised), e.g. 50% | % a day, e.g. 5% |
| **Conversion** | backtest std ≈ **10 × TradingView 1M** | TradingView 1M ≈ backtest std **÷ 10** |
""")
    st.caption(f"Conversion: for a random walk, the average daily high-low range is 1.6 × the daily std, so annualised "
               f"std = range × √252 / 1.6 = range × {VM_RATIO:.2f}. On this data the median ratio is about 10, but it "
               "varies by stock (middle half 8.8× to 11.7×), so compare ranks or per-date cut-offs, not fixed numbers.")

    c1, c2, c3, c4 = st.columns(4)
    lookback = c1.select_slider("Momentum lookback (trading days)", [63, 126, 189, 252], 252, key="vm_lb",
                                help="Used for the momentum rank shown next to each stock (252 = 12 months).")
    std_win = c2.select_slider("Backtest std window (trading days)", [21, 42, 63, 126], 63, key="vm_win",
                               help="63 = backtest default. 21 = the same length as TradingView's 30 calendar days.")
    drop = c3.slider("Drop most volatile (%)", 5, 30, 10, 5, key="vm_drop",
                     help="Both filters drop this share of the liquid stocks: the ones above the percentile cut-off.")
    min_adtv = c4.number_input("Min avg daily traded value (Rs crore)", 0.0, 10.0, 0.5, 0.5, key="vm_adtv",
                               help="Liquidity filter applied before both measures, as in the backtest.")
    P = vol_panels(str(DB), lookback, std_win)
    dates = list(P["std"].index)
    d = st.select_slider("Review date (month-end)", dates, value=dates[-1], key="vm_date",
                         format_func=lambda x: x.strftime("%d %b %Y"))
    df = vol_snapshot(P, d, drop, min_adtv)
    if df.empty:
        st.info("No liquid stocks with both measures on this date.")
        return
    cut_std, cut_tv = df.attrs["cut_std"], df.attrs["cut_tv"]
    n_drop = int(df.drop_std.sum())
    both = int((df.drop_std & df.drop_tv).sum())
    top20 = df[df.mom_rank <= 20]
    k = st.columns(5)
    k[0].metric("Liquid stocks", len(df))
    k[1].metric(f"Backtest cut-off (top {drop}%)", f"{cut_std:.1f}% a year", f"≈ {cut_std / 10:.2f}% in TradingView units",
                delta_color="off")
    k[2].metric(f"TradingView 1M cut-off (top {drop}%)", f"{cut_tv:.2f}% a day", f"≈ {cut_tv * 10:.0f}% a year",
                delta_color="off")
    k[3].metric("Both drop the same stock", f"{both} of {n_drop}", f"{both / max(n_drop, 1):.0%} agreement",
                delta_color="off")
    k[4].metric("Top-20 momentum names affected",
                f"{int(top20.drop_std.sum())} vs {int(top20.drop_tv.sum())}", "backtest vs TradingView",
                delta_color="off")
    st.caption(f"To mimic the backtest on TradingView on {d:%d %b %Y}, you would drop stocks with Volatility 1M above "
               f"{cut_tv:.2f}%. That removes a different set of stocks: only {both} of the {n_drop} are the same.")

    fig = go.Figure()
    for g, colr in VM_COLORS.items():
        sub = df[df.group == g]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["tv"], y=sub["std"], mode="markers", name=f"{g} ({len(sub)})",
            marker=dict(size=9 if g != "Kept by both" else 7, color=colr, line=dict(color=SURFACE, width=2),
                        opacity=1 if g != "Kept by both" else 0.6),
            text=sub.index, customdata=sub[["mom_rank", "roc", "pct_std", "pct_tv"]].values,
            hovertemplate="<b>%{text}</b><br>TradingView 1M %{x:.2f}% a day (pct %{customdata[3]:.0f})"
                          "<br>Backtest std %{y:.1f}% a year (pct %{customdata[2]:.0f})"
                          "<br>Momentum rank %{customdata[0]} (ROC %{customdata[1]:.0f}%)<extra></extra>"))
    fig.add_vline(x=cut_tv, line=dict(color=INK2, width=1, dash="dot"))
    fig.add_hline(y=cut_std, line=dict(color=INK2, width=1, dash="dot"))
    xs = np.linspace(df["tv"].min(), df["tv"].max(), 20)
    fig.add_trace(go.Scatter(x=xs, y=xs * 10, mode="lines", name="std = 10 × TradingView", hoverinfo="skip",
                             line=dict(color=MUTED, width=1, dash="dash")))
    style(fig, 460, "Backtest std (% a year)", hover="closest")
    fig.update_xaxes(title_text="TradingView Volatility 1M (% a day)", title_font_color=MUTED, showgrid=True,
                     gridcolor=GRID)
    fig.add_annotation(x=cut_tv, y=1, yref="paper", text=f"TV cut-off {cut_tv:.2f}%", showarrow=False,
                       xanchor="left", yanchor="top", font=dict(color=INK2, size=12))
    fig.add_annotation(x=0, xref="paper", y=cut_std, text=f"backtest cut-off {cut_std:.0f}%", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(color=INK2, size=12))
    st.markdown("**Each dot is a stock.** Right of the dotted vertical line = dropped by TradingView 1M; above the "
                "dotted horizontal line = dropped by the backtest. Dots in the top-left and bottom-right corners are "
                "the disagreements.")
    show(fig)

    st.subheader("Stock-by-stock mapping")
    f1, f2 = st.columns([2, 1])
    view = f1.radio("Show", ["All", "Disagreements only", "Top 30 by momentum"], horizontal=True, key="vm_view")
    t = df.copy()
    if view == "Disagreements only":
        t = t[t.drop_std != t.drop_tv]
    elif view == "Top 30 by momentum":
        t = t[t.mom_rank <= 30]
    out = pd.DataFrame({
        "symbol": t.index, "momentum_rank": t.mom_rank, "ROC_%": t.roc.round(1),
        "TradingView_1M_%_day": t.tv.round(2), "TV_as_annual_%_(x10)": (t.tv * 10).round(1),
        "backtest_std_%_year": t["std"].round(1), "backtest_std_in_TV_units_(/10)": (t["std"] / 10).round(2),
        "percentile_TradingView": t.pct_tv.round(0), "percentile_backtest": t.pct_std.round(0),
        "dropped_by_TradingView": t.drop_tv, "dropped_by_backtest": t.drop_std, "result": t.group})
    f2.download_button("Download this table (CSV)", out.to_csv(index=False), f"volatility_mapping_{d:%Y%m%d}.csv",
                       "text/csv", width="stretch")
    st.dataframe(out, width="stretch", hide_index=True, height=420)

    st.subheader("Over time")
    hist = []
    for dd in dates:
        x = vol_snapshot(P, dd, drop, min_adtv)
        if len(x) < 20:
            continue
        nd = max(int(x.drop_std.sum()), 1)
        hist.append({"date": dd, "TradingView 1M cut-off": x.attrs["cut_tv"],
                     "Backtest cut-off ÷ 10": x.attrs["cut_std"] / 10,
                     "agreement": (x.drop_std & x.drop_tv).sum() / nd * 100})
    h = pd.DataFrame(hist).set_index("date")
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Cut-off for the top {drop}%**, in TradingView units (% a day)")
        fig2 = go.Figure()
        for col, colr in (("TradingView 1M cut-off", SLOTS[2]), ("Backtest cut-off ÷ 10", SLOTS[1])):
            fig2.add_trace(go.Scatter(x=h.index, y=h[col], mode="lines", name=col, line=dict(color=colr, width=2),
                                      hovertemplate="%{y:.2f}%"))
        show(style(fig2, 300, "% a day"))
    with b:
        st.markdown("**Agreement**: share of the backtest's dropped stocks that TradingView 1M also drops")
        fig3 = go.Figure(go.Scatter(x=h.index, y=h["agreement"], mode="lines", name="Agreement",
                                    line=dict(color=SLOTS[0], width=2), hovertemplate="%{y:.0f}%"))
        fig3.add_hline(y=h["agreement"].mean(), line=dict(color=MUTED, width=1, dash="dot"),
                       annotation_text=f"average {h['agreement'].mean():.0f}%", annotation_font_color=INK2)
        show(style(fig3, 300, "% of dropped stocks").update_yaxes(range=[0, 100]))
    data_view(h.round(2), "Show the monthly numbers")
    st.caption("Why the backtest result differs: the TradingView measure counts a breakout's wide up-days as "
               "volatility (so it drops fresh momentum winners) and ignores overnight gaps. See README section 6.12.")


def page_segments():
    """Run the strategy separately on large, mid and small caps, each against buy & hold of its segment."""
    st.title("Market-cap segments")
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    st.caption("Same rules, traded only within one size segment at a time (top 20 of that segment, sell below "
               "rank 30). Each segment is compared with buy & hold of the same segment.")
    c1, c2, c3 = st.columns([3, 2, 2])
    method_label = c1.radio("Classify size by", list(METHODS), horizontal=True, help=METHOD_HELP)
    cost = c2.select_slider("Cost per side (bps)", COST_STEPS, ZB, help=COST_HELP)
    vf = c3.toggle("Volatility filter (drop top 10%)", value=False)
    method = METHODS[method_label]
    if not segments_ready(method):
        return
    if method == "official":
        st.info("Official lists are today's: applying them to past years flatters results (look-ahead bias). "
                "Switch to **Point-in-time liquidity rank** for a bias-free comparison.", icon="ℹ️")

    res = {}
    for seg, label in SEGMENT_LABELS.items():
        cfg = dict(cost_bps=float(cost), max_vol_pctile=0.9 if vf else 1.0, segment=seg, segment_method=method)
        res[label] = run_cached(str(DB), tuple(sorted(cfg.items())))

    tiles = st.columns(4)
    for col, (label, (out, rep)) in zip(tiles, res.items()):
        s, b = rep["strategy_net"], rep["buy_and_hold"]
        col.metric(label, f"{s['CAGR']:.1%} CAGR", f"{(s['CAGR'] - b['CAGR']) * 100:+.1f} pts vs its buy & hold")
    p = next(iter(res.values()))[1]["period"]
    st.caption(f"{p['start']} to {p['end']} ({p['years']} years) · {cost} bps per side · buy & hold has no costs")

    st.subheader("Growth of Rs 1 crore")
    log = st.toggle("Log scale", value=False, key="seg_log")
    eq = equity(pd.DataFrame({label: out["net"] for label, (out, _) in res.items()}))
    show(growth_chart(eq, SEGMENT_COLORS, {"All stocks": "dash"}, log=log))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Strategy (coloured) vs buy & hold (grey)")
        fig = go.Figure()
        labels = list(res)
        fig.add_trace(go.Bar(x=labels, y=[res[k][1]["strategy_net"]["CAGR"] * 100 for k in labels], name="Momentum strategy", showlegend=False,
                             marker_color=[SEGMENT_COLORS[k] for k in labels], hovertemplate="%{x}: %{y:.1f}%<extra>strategy</extra>"))
        fig.add_trace(go.Bar(x=labels, y=[res[k][1]["buy_and_hold"]["CAGR"] * 100 for k in labels], name="Buy & hold (same segment)",
                             marker_color=GRID if not DARK else AXIS, marker_line=dict(color=MUTED, width=1),
                             hovertemplate="%{x}: %{y:.1f}%<extra>buy & hold</extra>"))
        show(style(fig, 340, "CAGR %", hover="closest").update_layout(barmode="group", bargap=0.35, bargroupgap=0.08))
    with c2:
        st.subheader("Drawdown")
        show(drawdown_chart(drawdown(eq), SEGMENT_COLORS, height=340))

    st.subheader("Summary")
    rows = []
    for label, (out, rep) in res.items():
        s, b = rep["strategy_net"], rep["buy_and_hold"]
        rows.append({"Segment": label, "CAGR %": s["CAGR"] * 100, "Sharpe": s["Sharpe(rf=0)"], "Max DD %": s["MaxDD"] * 100,
                     "Rs 1 cr becomes (cr)": rep["rs_1cr_becomes_cr"]["strategy_net"],
                     "Buy & hold CAGR %": b["CAGR"] * 100, "Buy & hold Max DD %": b["MaxDD"] * 100,
                     "Annual turnover (x)": rep["avg_annual_turnover_x"]})
    st.dataframe(pd.DataFrame(rows).set_index("Segment").round(2), width="stretch")
    st.subheader("Calendar-year returns, strategy net (%)")
    yearly = pd.DataFrame({label: (1 + out["net"].fillna(0)).groupby(out.index.year).prod() - 1
                           for label, (out, _) in res.items()})
    yearly.index.name = "Year"
    st.dataframe((yearly * 100).round(1), width="stretch")
    st.caption("First and last years are partial.")


@st.cache_data
def index_close(mtime: float) -> pd.Series:
    """Nifty 500 daily closes from the local cache (mtime is only a cache key)."""
    return ic.load_index()


# ---------------------------------------------------------------- rolling returns

LOOKBACKS = {"3M": 63, "6M": 126, "9M": 189, "12M": 252}
ROLL_COLORS = {"3M": SLOTS[6], "6M": SLOTS[3], "9M": SLOTS[2], "12M": SLOTS[0], "Buy & hold": SLOTS[1],
               "Nifty 50": MUTED, "Nifty 500": SLOTS[4], "US S&P 500": MUTED, "World equal-weight": SLOTS[4]}


def roll_benchmarks() -> tuple:
    """(label, ingest.load_index name) of the two index benchmarks on the Rolling returns page for the dataset:
    Nifty 50 / Nifty 500, or for world indices the S&P 500 and the equal-weight world average (dataset currency)."""
    if DATASET.get("world"):
        pre = DATASET["index_prefix"]
        return (("US S&P 500", pre + "US S&P 500"), ("World equal-weight", pre + ingest.EQUAL_WEIGHT))
    suffix = "_long" if DATASET.get("long_index") else ""
    return (("Nifty 50", "nifty50" + suffix), ("Nifty 500", "nifty500" + suffix))


@st.cache_data(show_spinner="Running the 3M, 6M, 9M and 12M backtests ...")
def rolling_inputs(db: str, cfg_items: tuple, reinvest: str, benches: tuple) -> pd.DataFrame:
    """Daily net returns of the strategy at each lookback (share-based engine, same settings otherwise), plus buy &
    hold of the dataset's stocks (or indices) and the benchmark indices in `benches` ((label, load_index name)
    pairs, see roll_benchmarks), on the days all four variants are invested (the latest start of the four)."""
    import rolling
    cols = {}
    for name, lb in LOOKBACKS.items():
        items = tuple(sorted({**dict(cfg_items), "lookback": lb}.items()))
        cols[name] = run_stop_cached(db, items, 0.0, (), reinvest)[0]["net"]
    start = max(s.index[0] for s in cols.values())
    end = min(s.index[-1] for s in cols.values())
    r = pd.DataFrame(cols).loc[start:end].fillna(0.0)
    cfg = bt.Cfg(**dict(cfg_items))
    px = bt.restrict(cfg, panel(db)[0])[0]          # same universe and end date as the strategy
    r["Buy & hold"] = bt.buy_and_hold(px, r.index).values
    for label, name in benches:
        r[label] = rolling.index_returns(r.index, ingest.load_index(name))
    return r


def page_rolling():
    """Rolling returns and day-by-day hit rates of the 3M / 6M / 9M / 12M strategies vs buy & hold and the indices."""
    import rolling
    st.title("Rolling returns: 3M vs 6M vs 9M vs 12M")
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    world = bool(DATASET.get("world"))
    benches = roll_benchmarks()
    b1, b2 = (b[0] for b in benches)
    unit = "indices" if world else "stocks"
    st.caption(f"Runs the strategy at each ROC lookback (3, 6, 9 and 12 months) with the other settings below, and "
               f"compares each with buy & hold of the dataset's {unit} and the {b1} / {b2} price indices "
               + ("(in the dataset's currency; the equal-weight world index is the average daily return of all "
                  "indices priced that day, before costs). " if world else
                  "(no dividends, so the indices lose about 1–1.5 points a year here). ")
               + "Share-based engine, no stop-loss.")
    if world and DATASET.get("end"):
        st.info(f"Period: from the start date below to **{pd.Timestamp(DATASET['end']):%d %b %Y}** (later prices are "
                "not used).")
    d = bt.Cfg(**DATASET.get("base", {}))
    with st.form("roll_cfg"):
        c1, c2, c3, c4 = st.columns(4)
        review = c1.selectbox("Review period", list(REVIEW_OPTIONS))
        top_n = c1.slider(f"{unit.capitalize()} held (top N)", 1 if world else 5, 20 if world else 50, d.top_n)
        buffer = c1.slider("Sell when rank falls below", 1 if world else 5, 40 if world else 100, d.buffer,
                           help="must be ≥ top N")
        steps = sorted({*COST_STEPS, DATASET.get("cost_bps", 0)})
        cost = c2.select_slider("Cost per side (bps)", steps, DATASET.get("cost_bps", 0), help=COST_HELP)
        reinvest_label = c2.selectbox("Reinvestment", list(REINVEST_OPTIONS))
        start = c2.date_input("Start date", pd.Timestamp(DATASET.get("default_start", d.start)),
                              min_value=pd.Timestamp(DATASET.get("min_start", "2005-01-01")),
                              help="All four lookbacks are measured from the latest date on which all of them are "
                                   "invested (at or after this date).")
        drop = c3.slider("Drop most volatile (%)", 0, 50, 5, 1, help="0 = volatility filter off")
        vwin = c3.select_slider("Volatility window (trading days)", [21, 42, 63, 126, 252], 21)
        vfreq = c3.selectbox("Volatility measure", list(VOL_MEASURES))
        months = c4.select_slider("Rolling window (months)", [6, 12, 24, 36], 12,
                                  help="Each rolling return covers this many CALENDAR months, ending on every trading day.")
        excluded = []
        if world:
            adtv = 0.0
            excluded = c4.multiselect("Leave out indices", world_names(), default=[], placeholder="None (all indices)",
                                      help="Never bought, and left out of buy & hold (not of the two index "
                                           "benchmarks). E.g. markets with no US-listed ETF.")
        else:
            adtv = c4.slider("Min avg daily traded value (Rs crore)", 0.0, 10.0, d.min_adtv_cr, 0.5)
        go_ = st.form_submit_button("Run", type="primary")
    if buffer < top_n:
        st.error("'Sell when rank falls below' must be at least the number of stocks held.")
        return
    if not go_ and "roll_ran" not in st.session_state:
        st.info("Pick settings and press **Run** (four backtests, about 10 seconds the first time).")
        return
    st.session_state["roll_ran"] = True
    cfg = dict(review_days=REVIEW_OPTIONS[review], top_n=top_n, buffer=buffer, cost_bps=float(cost),
               min_adtv_cr=float(adtv), start=str(start), max_vol_pctile=1 - drop / 100, vol_window=vwin,
               vol_freq=VOL_MEASURES[vfreq])
    if excluded:
        cfg["exclude"] = "|".join(sorted(excluded))
    if DATASET.get("end"):
        cfg["end"] = DATASET["end"]
    r = rolling_inputs(str(DB), tuple(sorted(cfg.items())), REINVEST_OPTIONS[reinvest_label], benches)
    roll = rolling.rolling_returns(r, months)
    if roll.empty:
        st.warning(f"The period is shorter than {months} months; pick a shorter rolling window or an earlier start.")
        return
    bench = st.radio("Compare with", [b1, b2, "Buy & hold"], horizontal=True, key="roll_bench",
                     help="Benchmark for 'windows ahead' and 'days ahead / behind'.")
    st.caption(f"{r.index[0]:%d %b %Y} to {r.index[-1]:%d %b %Y} · {len(r)} trading days · {cost} bps per side · "
               f"{len(roll)} rolling {months}-month windows (the first ends {roll.index[0]:%d %b %Y}). "
               f"Buy & hold: equal split across every {unit[:-1] if not world else 'index'} priced on the first "
               "day, never traded.")

    st.subheader("Summary")
    summ = rolling.summary(r, roll, bench)
    shown = summ.rename(columns={
        "CAGR_%": "CAGR %", "MaxDD_%": "Max drawdown %", "Rs_1cr_becomes_cr": "Rs 1 cr becomes (cr)",
        "worst_roll_%": f"Worst {months}M %", "median_roll_%": f"Median {months}M %", "best_roll_%": f"Best {months}M %",
        "windows_with_loss_%": "Windows with a loss %", "windows_ahead_%": f"Windows ahead of {bench} %",
        "days_ahead_%": f"Days ahead of {bench} %", "days_behind_%": f"Days behind {bench} %",
        "avg_gap_ahead_pts": "Avg gap, days ahead (pts)", "avg_gap_behind_pts": "Avg gap, days behind (pts)"})
    st.dataframe(shown.style.format("{:.2f}", na_rep="–"), width="stretch")
    best = summ.loc[list(LOOKBACKS), "CAGR_%"].idxmax()
    st.caption(f"Highest CAGR: **{best}** ({summ.at[best, 'CAGR_%']:.1f}%). Days ahead / behind compare daily returns "
               "(a tie counts as neither). The average gaps show how far ahead or behind the strategy is on those days.")

    st.subheader(f"Rolling {months}-month return")
    pick = st.multiselect("Lines", list(LOOKBACKS) + ["Buy & hold", b1, b2],
                          default=list(LOOKBACKS) + [bench], key="roll_lines")
    fig = go.Figure()
    for col in pick:
        s = roll[col]
        fig.add_trace(go.Scatter(x=s.index, y=s, name=f"{col} · median {s.median():.1f}%", mode="lines",
                                 line=dict(color=ROLL_COLORS[col], width=2 if col in LOOKBACKS else 1.5,
                                           dash="solid" if col in LOOKBACKS else "dash"),
                                 hovertemplate="%{y:.1f}%"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    show(style(fig, 420, f"Return over the previous {months} months (%)"))
    data_view(roll.round(2), "Show rolling returns")

    st.subheader("Calendar-year returns (%)")
    cal = rolling.calendar_returns(r)
    cal.index.name = "Year"
    st.dataframe(cal.style.format("{:.1f}"), width="stretch")
    st.caption(f"{r.index[0].year} and {r.index[-1].year} may be part years "
               f"(from {r.index[0]:%d %b}, to {r.index[-1]:%d %b}).")

    st.subheader("Year by year against the benchmark")
    lb = st.radio("Lookback", list(LOOKBACKS), index=3, horizontal=True, key="roll_lb")
    if lb == bench:
        return
    yv = rolling.yearly_vs(r, roll, lb, bench)
    st.dataframe(yv.rename(columns=lambda c: c.replace("Strategy", lb).replace("Benchmark", bench))
                 .style.format("{:.1f}", na_rep="–"), width="stretch")
    st.caption(f"Rolling columns: the {months}-month windows ENDING in that year. Windows ahead: share of those "
               f"windows where {lb} beat {bench}. Days ahead / behind: share of that year's trading days on which "
               f"{lb}'s daily return was above / below {bench}'s.")


def page_index():
    """Daily out/under-performance of the strategy vs the Nifty 500 index (same maths as index_compare.py)."""
    st.title("Strategy vs Nifty 500")
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    if not ic.INDEX_CSV.exists():
        st.warning("Nifty 500 index data not downloaded yet (needs `pip install yfinance`).")
        if st.button("Download Nifty 500 index from Yahoo Finance"):
            try:
                ic.load_index(refresh=True)
                st.rerun()
            except Exception as e:                       # e.g. yfinance missing or no network
                st.error(f"Download failed: {e}. Run `python index_compare.py --refresh-index` in the repo root.")
        return
    st.caption("Daily close-to-close returns of the strategy (after costs) vs the Nifty 500 price index "
               "(^CRSLDX, no dividends), on the same trading days.")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    cost = c1.select_slider("Cost per side (bps)", COST_STEPS, ZB, help=COST_HELP)
    vf = c2.toggle("Volatility filter (drop top 10%)", value=False)
    seg_label = c3.selectbox("Market-cap segment", list(SEGMENT_LABELS.values()))
    method_label = c4.radio("Classify size by", list(METHODS), horizontal=True, help=METHOD_HELP)
    segment = {v: k for k, v in SEGMENT_LABELS.items()}[seg_label]
    method = METHODS[method_label]
    if segment != "all" and not segments_ready(method):
        return
    if DATASET["note"]:
        st.info("10-year data includes dividends but the index does not, so the strategy gets about "
                "1-1.5 pts/yr of extra credit here (plus the survivorship bias noted in the sidebar).", icon="ℹ️")

    cfg = dict(cost_bps=float(cost), max_vol_pctile=0.9 if vf else 1.0, segment=segment, segment_method=method)
    out, _ = run_cached(str(DB), tuple(sorted(cfg.items())))
    df = ic.align(out["net"], index_close(ic.INDEX_CSV.stat().st_mtime))
    res, yearly = ic.compare(df["strategy"], df["nifty500"])
    s, i = df["strategy"], df["nifty500"]
    names = {"strategy": "Momentum strategy", "nifty500": "Nifty 500"}
    colors = {"Momentum strategy": SLOTS[0], "Nifty 500": SLOTS[2]}

    rk, lh = res["risk_vs_index"], res["longer_horizons"]
    t = st.columns(5)
    t[0].metric(f"CAGR (Nifty 500: {res['cagr_%']['nifty500']:.1f}%)", f"{res['cagr_%']['strategy']:.1f}%",
                f"{res['cagr_%']['gap_pts']:+.1f} pts vs index")
    t[1].metric("Days beating the index", f"{res['daily']['outperform_days_%']:.1f}%",
                help="Share of trading days the strategy's return beat the index's.")
    t[2].metric("Beta", f"{rk['beta']:.2f}", help="Above 1: moves more than the index, both up and down.")
    t[3].metric("Alpha a year", f"{rk['alpha_annual_%']:+.1f}%", help="Return not explained by the index's moves.")
    t[4].metric("Information ratio", f"{rk['information_ratio']:.2f}",
                help="Excess return per unit of tracking error; above 0.5 is good, above 1 is strong.")
    pr = res["period"]
    st.caption(f"{pr['start']} to {pr['end']} · {pr['days']} trading days · {cost} bps per side · "
               f"beats the index in {lh['months_beating_index_%']:.0f}% of months and {lh['years_beating_index']} years · "
               f"correlation {rk['correlation']:.2f} · tracking error {rk['tracking_error_%']:.1f}%")

    st.subheader("Growth of Rs 1 crore")
    log = st.toggle("Log scale", value=False, key="idx_log")
    eq = equity(df.rename(columns=names))
    show(growth_chart(eq, colors, log=log))

    rd = res["relative_drawdown"]
    st.subheader("Relative performance: strategy ÷ Nifty 500")
    rel = eq["Momentum strategy"] / eq["Nifty 500"]
    fig = go.Figure(go.Scatter(x=rel.index, y=rel, mode="lines", line=dict(color=SLOTS[0], width=2),
                               name="Strategy ÷ index", hovertemplate="%{y:.2f}x"))
    fig.add_hline(y=1, line=dict(color=AXIS, width=1))
    end = rd["recovered"] if rd["recovered"] != "not yet" else str(rel.index[-1].date())
    fig.add_vrect(x0=rd["peak"], x1=end, fillcolor=LOSS, opacity=0.08, line_width=0)
    show(style(fig, 320, "Rising = beating the index"))
    st.caption(f"Shaded: worst stretch of falling behind, {rd['worst_relative_drawdown_%']}% relative "
               f"({rd['peak']} to {rd['trough']}; recovered: {rd['recovered']}; {rd['months_behind']} months).")

    st.subheader("Rolling 1-year return gap (strategy minus index)")
    roll = lambda r: np.expm1(np.log1p(r).rolling(252).sum())
    gap = ((roll(s) - roll(i)) * 100).dropna()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gap.index, y=gap.clip(lower=0), mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(42,120,214,0.25)" if not DARK else "rgba(57,135,229,0.3)",
                             name="Ahead", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=gap.index, y=gap.clip(upper=0), mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(227,73,72,0.25)", name="Behind", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=gap.index, y=gap, mode="lines", line=dict(color=INK2, width=1.5),
                             name="1-year gap", hovertemplate="%{y:+.1f} pts"))
    show(style(fig, 300, "Points", yfmt=None))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Index up days vs down days")
        up, dn = res["when_index_rises"], res["when_index_falls"]
        cats = [f"Index up ({up['days']} days)", f"Index down ({dn['days']} days)"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cats, y=[up["strategy_avg_%"], dn["strategy_avg_%"]], name="Momentum strategy",
                             marker_color=SLOTS[0], hovertemplate="%{y:+.2f}% a day<extra>strategy</extra>"))
        fig.add_trace(go.Bar(x=cats, y=[up["index_avg_%"], dn["index_avg_%"]], name="Nifty 500",
                             marker_color=SLOTS[2], hovertemplate="%{y:+.2f}% a day<extra>Nifty 500</extra>"))
        show(style(fig, 330, "Average daily return %", hover="closest").update_layout(barmode="group", bargap=0.4))
        st.caption(f"Beats the index on {up['strategy_beats_index_%']}% of up days and "
                   f"{dn['strategy_beats_index_%']}% of down days. Upside capture {up['upside_capture_%']}%, "
                   f"downside capture {dn['downside_capture_%']}%.")
    with c2:
        st.subheader("Daily gap vs the index")
        g = (s - i) * 100
        fig = go.Figure()
        bins = dict(start=float(np.floor(g.min())), size=0.25)
        for name, d, col in (("Behind", g[g < 0], LOSS), ("Ahead", g[g >= 0], GAIN)):
            fig.add_trace(go.Histogram(x=d, name=f"{name} · {len(d)} days", marker_color=col, xbins=bins,
                                       hovertemplate="%{x}%: %{y} days<extra></extra>"))
        fig.update_layout(barmode="overlay", bargap=0.05)
        show(style(fig, 330, "Days", hover="closest").update_xaxes(title_text="Strategy minus index, % a day",
                                                                   ticksuffix="%", range=[-4, 4]))
        st.caption(f"Average gap when ahead +{res['daily']['avg_gap_when_ahead_%']}%, when behind "
                   f"{res['daily']['avg_gap_when_behind_%']}%. Longest streak ahead "
                   f"{res['daily']['longest_ahead_streak_days'][0]} days, behind "
                   f"{res['daily']['longest_behind_streak_days'][0]} days.")

    st.subheader("Monthly out/under-performance vs Nifty 500")
    fig, tbl = monthly_heatmap((1 + s) / (1 + i) - 1)
    show(fig)
    data_view(tbl, "Show monthly table (%)")
    st.caption("Each cell: strategy growth ÷ index growth over the month, minus 1. Blue = ahead, red = behind.")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Year by year (%)")
        yt = yearly.rename(columns={"strategy_%": "Strategy", "nifty500_%": "Nifty 500", "gap_pts": "Gap (pts)",
                                    "days_ahead_%": "Days ahead %"})
        yt.index.name = "Year"
        st.dataframe(yt, width="stretch")
        st.caption("First and last years are partial.")
    with c2:
        st.subheader("Biggest single days vs index")
        days = [("Best", d, v) for d, v in res["daily"]["best_days_vs_index"].items()] + \
               [("Worst", d, v) for d, v in res["daily"]["worst_days_vs_index"].items()]
        st.dataframe(pd.DataFrame(days, columns=["", "Date", "Gap (pts)"]), hide_index=True, width="stretch")
    with st.expander("All statistics (same as results/.../index_compare/summary.json)"):
        st.json(res)


# ---------------------------------------------------------------- Nifty 50 hedge check (quarter by quarter)

HEDGE_OTM = [2, 3, 5, 7, 10, 15]        # strike this % below the Nifty on the quarter's first day
HEDGE_COVER = [25, 50, 75, 100]         # share of the portfolio value hedged


@st.cache_data(show_spinner="Pricing the puts ...")
def hedge_grid(port_ret: pd.Series, otms: tuple, covers: tuple, skew: float) -> tuple[pd.DataFrame, dict]:
    """check_summary for every strike x cover combination, plus each combination's quarter table."""
    import hedge
    nifty, vix = ingest.load_index("nifty50_long"), ingest.load_index("india_vix")
    rows, tables = [], {}
    for o in otms:
        for c in covers:
            q = hedge.quarterly_check(nifty, vix, port_ret, o / 100, c / 100, skew / 100)
            tables[(o, c)] = q
            rows.append(dict(strike_below_pct=o, cover_pct=c, **hedge.check_summary(q)))
    return pd.DataFrame(rows), tables


def page_hedge():
    """Calendar-quarter Nifty 50 put check: Nifty on the first trading day vs the last, payout beyond the strike,
    for many strike / size combinations at once."""
    st.title("Nifty 50 hedge check: quarter by quarter")
    if not DB.exists():
        st.warning(f"{DB.relative_to(paths.ROOT)} not found. Run `{DATASET['cmd']}` first.")
        return
    st.caption("Each calendar quarter (1 Jan–31 Mar, 1 Apr–30 Jun, ...): a Nifty 50 put is bought at the close on the "
               "first trading day, with its strike a set % below the Nifty, and settled at the close on the last "
               "trading day. If the Nifty fell further than the strike, the hedge pays the extra fall × the value "
               "hedged. The put's cost is an estimate (Black-Scholes, India VIX + skew), as no real option prices "
               "are available. The portfolio is the base strategy (default settings) on the dataset in the sidebar; "
               "each quarter's payout minus cost is added to it and compounds. The *Run a backtest* page has the "
               "full model at real expiry dates.")
    c1, c2, c3, c4 = st.columns(4)
    start = c1.date_input("Start date", pd.Timestamp(DATASET.get("default_start", "2008-01-01")),
                          min_value=pd.Timestamp("2005-01-01"), key="hc_start",
                          help="India VIX starts Mar 2008; before that the Nifty's realised volatility is used.")
    otms = c2.multiselect("Strike below the Nifty (%)", HEDGE_OTM, [3, 5, 10], key="hc_otm",
                          help="5 = the put pays only on the part of a quarter's fall beyond 5%.")
    covers = c3.multiselect("Hedge size (% of portfolio)", HEDGE_COVER, [50, 100], key="hc_cover")
    skew = c4.slider("Skew (vol points over India VIX)", 0, 8, 2, key="hc_skew",
                     help="Out-of-the-money puts cost more than the VIX implies; raise this to test dearer puts.")
    if not otms or not covers:
        st.info("Pick at least one strike and one hedge size.")
        return
    out, _ = run_cached(str(DB), tuple(sorted(dict(start=str(start)).items())))
    port = out["net"]
    grid, tables = hedge_grid(port, tuple(sorted(otms)), tuple(sorted(covers)), float(skew))
    if grid.empty or "quarters" not in grid:
        st.warning("No complete quarter in this period; pick an earlier start date.")
        return
    g0 = grid.iloc[0]
    st.caption(f"{tables[(g0.strike_below_pct, g0.cover_pct)]['start'].iloc[0]:%d %b %Y} to "
               f"{tables[(g0.strike_below_pct, g0.cover_pct)]['end'].iloc[-1]:%d %b %Y} · {int(g0.quarters)} quarters · "
               f"no hedge: Rs 1 cr becomes {g0.final_no_hedge:.2f} cr, CAGR {g0.cagr_no_hedge:.1%}, worst quarter "
               f"{g0.worst_q_no_hedge:.1f}%, max drawdown {g0.dd_no_hedge:.1%} (on quarter-end values).")

    st.subheader("Every combination")
    gap = (grid.pivot(index="strike_below_pct", columns="cover_pct", values="cagr_hedged")
           - grid.pivot(index="strike_below_pct", columns="cover_pct", values="cagr_no_hedge")) * 100
    lim = max(float(np.nanmax(np.abs(gap.values))), 0.1)
    fig = go.Figure(go.Heatmap(
        z=gap.values, x=[f"{c}% hedged" for c in gap.columns], y=[f"{o}% below" for o in gap.index],
        zmid=0, zmin=-lim, zmax=lim, colorscale=[[0, LOSS], [0.5, MID], [1, GAIN]], xgap=2, ygap=2,
        text=np.vectorize(lambda v: f"{v:+.1f} pts")(gap.values), texttemplate="%{text}",
        textfont=dict(size=13, color=INK), hovertemplate="Strike %{y}, %{x}: CAGR %{z:+.2f} pts<extra></extra>",
        colorbar=dict(title="CAGR pts", thickness=10)))
    style(fig, 80 + 44 * len(gap), hover="closest")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", type="category", title_text="Strike")
    st.markdown("**Effect on CAGR** (hedged minus no hedge; blue = the hedge helped)")
    show(fig)
    shown = pd.DataFrame({
        "Strike below Nifty %": grid["strike_below_pct"], "Hedge size %": grid["cover_pct"],
        "Quarters paid out": grid["paid_out"], "Payouts (cr)": grid["payout"], "Put cost (cr)": grid["premium"],
        "Net (cr)": grid["net"], "Rs 1 cr becomes (cr)": grid["final_hedged"],
        "CAGR %": grid["cagr_hedged"] * 100, "CAGR vs no hedge (pts)": (grid["cagr_hedged"] - grid["cagr_no_hedge"]) * 100,
        "Worst quarter %": grid["worst_q_hedged"], "Max drawdown %": grid["dd_hedged"] * 100})
    st.dataframe(shown.style.format({c: "{:.2f}" for c in shown.columns[3:]}), width="stretch", hide_index=True)
    st.caption("Payouts, cost and net are in Rs crore for Rs 1 crore at the start, at the hedged portfolio's size "
               "each quarter. Net can be negative while CAGR still improves: payouts arrive after crashes and are "
               "reinvested at low prices. Option trading costs and tax are ignored.")

    st.subheader("Quarter by quarter")
    k1, k2, k3 = st.columns(3)
    combos = [(int(o), int(c)) for o, c in zip(grid["strike_below_pct"], grid["cover_pct"])]
    pick = k1.selectbox("Combination", combos, format_func=lambda oc: f"Strike {oc[0]}% below, {oc[1]}% hedged",
                        index=combos.index((5, 100)) if (5, 100) in combos else 0, key="hc_pick")
    pts = k2.number_input("Show quarters where the Nifty fell at least (points)", 0, 5000, 500, 100, key="hc_pts",
                          help="0 = every quarter. 500 points was 8% of the Nifty in 2008 but under 2% in 2026.")
    only_paid = k3.toggle("Only quarters that paid out", False, key="hc_paid")
    q = tables[pick]
    eq = pd.DataFrame({"No hedge": q["value_no_hedge"].values, "Hedged": q["value_hedged"].values},
                      index=pd.to_datetime(q["end"]))
    eq = pd.concat([pd.DataFrame({"No hedge": [1.0], "Hedged": [1.0]}, index=[pd.Timestamp(q["start"].iloc[0])]), eq])
    show(growth_chart(eq, {"No hedge": MUTED, "Hedged": SLOTS[0]}, height=340))
    view = q[q["nifty_pts"] <= -pts] if pts else q
    if only_paid:
        view = view[view["payout"] > 0]
    tbl = pd.DataFrame({
        "Quarter": view["quarter"], "Nifty start": view["nifty_start"], "Nifty end": view["nifty_end"],
        "Change (pts)": view["nifty_pts"], "Change %": view["nifty_pct"], "Strike": view["strike"],
        "Beyond strike %": view["beyond_strike_pct"], "Volatility used %": view["iv_pct"],
        "Put cost %": view["put_cost_pct"], "Portfolio %": view["portfolio_pct"],
        "Portfolio at start (cr)": view["value_start"], "Payout (cr)": view["payout"],
        "Put cost (cr)": view["premium"], "Net (cr)": view["net"]})
    st.dataframe(tbl.style.format({**{c: "{:,.0f}" for c in ["Nifty start", "Nifty end", "Change (pts)", "Strike"]},
                                   **{c: "{:.2f}" for c in tbl.columns[4:]}}), width="stretch", hide_index=True)
    st.caption(f"{len(view)} of {len(q)} quarters shown. Put cost % = cost per Rs 100 hedged. Beyond strike % = the "
               "part of the Nifty's fall the put pays on.")
    st.download_button("Download all quarters (CSV)", q.to_csv(index=False),
                       f"hedge_check_{pick[0]}pct_{pick[1]}cover.csv")


choice = st.sidebar.radio("Dataset", list(DATASETS), key="dataset", index=list(DATASETS).index(DEFAULT_DATASET),
                          help="Main = the README's headline results. 10 years = section 6.6. 2015 index list = section 6.9 (no survivorship bias from today's list). Nifty 250 = section 6.12. World indices = 39 country indices in US dollars (two fixed periods) or local currency (Run a backtest and Rolling returns).")
DATASET = DATASETS[choice]
RES, DB = DATASET["res"], DATASET["db"]
if DATASET["note"]:
    st.sidebar.warning(DATASET["note"], icon="⚠️")
if DATASET.get("world"):           # rule runner + rolling returns: the other pages read stock results or the Nifty
    nav = st.navigation([st.Page(page_run, title="Run a backtest", icon="⚙️", default=True),
                         st.Page(page_rolling, title="Rolling returns", icon="🔁")])
    nav.run()
    st.stop()
nav = st.navigation([
    st.Page(page_overview, title="Overview", icon="📊", default=True),
    st.Page(page_trades, title="Trades", icon="🧾"),
    st.Page(page_experiments, title="Experiments", icon="🧪"),
    st.Page(page_combinations, title="All combinations", icon="🏁"),
    st.Page(page_vol_mapping, title="Volatility: TV vs backtest", icon="📐"),
    st.Page(page_segments, title="Segments", icon="🧩"),
    st.Page(page_index, title="vs Nifty 500", icon="📈"),
    st.Page(page_run, title="Run a backtest", icon="⚙️"),
    st.Page(page_rolling, title="Rolling returns", icon="🔁"),
    st.Page(page_hedge, title="Hedge check", icon="🛡️"),
])
nav.run()
