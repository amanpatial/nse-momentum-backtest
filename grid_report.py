"""Summary report of the grid.py results: one row per combination, robustness checks, and a ranking.

Usage: python grid_report.py --db data/nifty250_tv.duckdb --grid results/nifty250tv/grid

Reads <grid>/summary.csv and daily_returns.csv (from grid.py), then adds for every combination:
  * period stability: CAGR 2015-2020 vs 2021-2026, worst / best calendar year, worst rolling 3-year CAGR
  * schedule robustness: the same run with the review days shifted 4 ways (offset = review_days x k/5);
    a fixed 15/30/45-day cycle can look good or bad depending on which days the reviews happen to land on
  * cost robustness: the same run at --cost-bps-high (default 20 bps per side instead of 12)
  * score = mean Sharpe over the 5 schedules (robust risk-adjusted return); rank 1 = best
Writes <grid>/all_combinations.csv, <grid>/report.html (filterable, sortable table; open in a browser)
and <grid>/by_setting.csv. If <grid>/recommendation.md exists (written after reviewing the numbers),
it is shown at the top of report.html. --html-only rebuilds report.html without the reruns.
"""
from __future__ import annotations
import argparse
import itertools
import json
import pathlib

import numpy as np
import pandas as pd

import backtest as bt
from backtest import every_n_days
from grid import LOOKBACK, MARKET, REVIEW_DAYS, STOPS, VOL, VOL_DEFS, nifty50_closes, run_name
import paths
from stoploss_backtest import load, simulate


def period_stats(r: pd.Series) -> dict:
    """Stability metrics from one daily return series."""
    r = r.dropna()
    eq = (1 + r).cumprod()
    yearly = eq.groupby(eq.index.year).last().pct_change()
    yearly.iloc[0] = eq.groupby(eq.index.year).last().iloc[0] - 1
    cagr = lambda x: (1 + x).prod() ** (252 / len(x)) - 1 if len(x) else np.nan
    roll3 = (eq / eq.shift(756)) ** (1 / 3) - 1
    s = bt.stats(r)
    return {"Calmar": round(s["CAGR"] / abs(s["MaxDD"]), 2) if s["MaxDD"] else np.nan,
            "CAGR_2015_2020_%": round(cagr(r[r.index.year <= 2020]) * 100, 1),
            "CAGR_2021_2026_%": round(cagr(r[r.index.year >= 2021]) * 100, 1),
            "worst_year_%": round(yearly.min() * 100, 1), "best_year_%": round(yearly.max() * 100, 1),
            "losing_years": int((yearly < 0).sum()),
            "worst_3y_CAGR_%": round(roll3.min() * 100, 1)}


def main():
    """CLI: enrich the grid summary with robustness checks and write CSV + HTML reports."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(paths.DB_TV250))
    ap.add_argument("--grid", default=str(paths.RESULTS_TV250_DIR / "grid"))
    ap.add_argument("--index-csv", default=str(paths.NIFTY50_2013))
    ap.add_argument("--cost-bps", type=float, default=12.0, help="cost used by grid.py")
    ap.add_argument("--cost-bps-high", type=float, default=20.0, help="cost for the robustness rerun")
    ap.add_argument("--offsets", type=int, default=4, help="extra shifted review schedules per run")
    ap.add_argument("--html-only", action="store_true",
                    help="rebuild report.html from an existing all_combinations.csv (no reruns)")
    a = ap.parse_args()
    g = pathlib.Path(a.grid)
    summ = pd.read_csv(g / "summary.csv")
    daily = pd.read_csv(g / "daily_returns.csv", index_col=0, parse_dates=True)
    bench = pd.read_csv(g / "benchmarks.csv")
    if a.html_only:
        old = pd.read_csv(g / "all_combinations.csv")         # robustness columns from the last full run
        keep = ["run"] + [c for c in old.columns if c not in summ.columns]
        df = summ.merge(old[keep], on="run").sort_values("score_rank").reset_index(drop=True)
        df.to_csv(g / "all_combinations.csv", index=False)       # picks up new grid.py columns (e.g. after tax)
        by = by_setting(df, a)
        by.to_csv(g / "by_setting.csv", index=False)
        on = bt.market_on(daily.index, nifty50_closes(a.index_csv), bt.Cfg(market_ema=200))
        write_html(g / "report.html", df, by, bench, daily.index, a, on.mean())
        print(f"-> {g / 'report.html'}")
        return

    close, opn, low, to = load(a.db)
    vol_def = summ["vol_definition"].iloc[0] if "vol_definition" in summ else "std63"   # same as grid.py used
    vol_freq, vol_window = VOL_DEFS[vol_def]
    high = bt.load_high_low(a.db)[0] if vol_freq in bt.TV_VOL_DAYS else None
    dates = close.index
    start = dates[max(LOOKBACK.values())]
    mkt_on = bt.market_on(dates, nifty50_closes(a.index_csv), bt.Cfg(market_ema=200, market_check="daily"))

    reinvest = summ["reinvest"].iloc[0] if "reinvest" in summ else "equal_weight"   # same rule as grid.py used
    rows = []
    grid = list(itertools.product(LOOKBACK, REVIEW_DAYS, STOPS, VOL, MARKET))
    for i, (lb, rev, stop, vol, mkt) in enumerate(grid, 1):
        name = run_name(lb, rev, stop, vol, mkt)
        mk = mkt_on if mkt != "none" else None
        row = {"run": name, **period_stats(daily[name])}
        base = bt.stats(daily[name])
        cagrs, sharpes, dds = [base["CAGR"]], [base["Sharpe(rf=0)"]], [base["MaxDD"]]
        for k in range(1, a.offsets + 1):
            cfg = bt.Cfg(lookback=LOOKBACK[lb], cost_bps=a.cost_bps, max_vol_pctile=VOL[vol],
                         vol_freq=vol_freq, vol_window=vol_window)
            reb = [start] + every_n_days(dates, start + pd.Timedelta(days=round(rev * k / (a.offsets + 1))), rev)
            r, _, _ = simulate(close, opn, low, to, cfg, stop, reb, mk, reinvest=reinvest, high=high)
            s = bt.stats(r[r.index >= start])
            cagrs.append(s["CAGR"]); sharpes.append(s["Sharpe(rf=0)"]); dds.append(s["MaxDD"])
        cfg = bt.Cfg(lookback=LOOKBACK[lb], cost_bps=a.cost_bps_high, max_vol_pctile=VOL[vol],
                     vol_freq=vol_freq, vol_window=vol_window)
        r, _, _ = simulate(close, opn, low, to, cfg, stop, every_n_days(dates, start, rev), mk, reinvest=reinvest,
                           high=high)
        hi = bt.stats(r[r.index >= start])
        row.update({"CAGR_min_schedules_%": round(min(cagrs) * 100, 1),
                    "CAGR_mean_schedules_%": round(np.mean(cagrs) * 100, 1),
                    "CAGR_max_schedules_%": round(max(cagrs) * 100, 1),
                    "Sharpe_mean_schedules": round(float(np.mean(sharpes)), 3),
                    "MaxDD_worst_schedules_%": round(min(dds) * 100, 1),
                    f"CAGR_at_{a.cost_bps_high:g}bps_%": round(hi["CAGR"] * 100, 1)})
        rows.append(row)
        print(f"\r{i}/{len(grid)} {name:32s}", end="", flush=True)
    print()

    df = summ.merge(pd.DataFrame(rows), on="run")
    df["score_rank"] = df["Sharpe_mean_schedules"].rank(ascending=False, method="min").astype(int)
    df = df.sort_values("score_rank").reset_index(drop=True)
    df.to_csv(g / "all_combinations.csv", index=False)

    by = by_setting(df, a)
    by.to_csv(g / "by_setting.csv", index=False)
    write_html(g / "report.html", df, by, bench, daily.index, a, (mkt_on[mkt_on.index >= start]).mean())
    print(df.head(15)[["score_rank", "run", "CAGR_%", "CAGR_mean_schedules_%", "CAGR_min_schedules_%",
                       "Sharpe_mean_schedules", "MaxDD_worst_schedules_%", f"CAGR_at_{a.cost_bps_high:g}bps_%",
                       "worst_year_%"]].to_string(index=False))
    print(f"-> {g / 'all_combinations.csv'}, {g / 'by_setting.csv'}, {g / 'report.html'}")


def by_setting(df: pd.DataFrame, a) -> pd.DataFrame:
    """Mean of the key metrics for each value of each setting."""
    dims = ["lookback", "review_days", "stop_loss", "vol_filter", "market_filter"]
    metrics = [c for c in ["CAGR_%", "CAGR_after_tax_%", "CAGR_mean_schedules_%", "Sharpe", "Sharpe_after_tax",
                           "Sharpe_mean_schedules", "MaxDD_%", "worst_year_%", f"CAGR_at_{a.cost_bps_high:g}bps_%",
                           "tax_drag_pts", "annual_turnover_x"] if c in df]
    return pd.concat([df.groupby(d)[metrics].mean().round(2).reset_index().rename(columns={d: "value"})
                      .assign(setting=d) for d in dims])[["setting", "value"] + metrics]


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Momentum grid report</title>
<style>
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#0b0b0b;background:#fcfcfb}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 8px} .muted{color:#52514e}
table{border-collapse:collapse;font-variant-numeric:tabular-nums} th,td{padding:4px 8px;border-bottom:1px solid #e1e0d9;text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:#f0efec;cursor:pointer;user-select:none} td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
tr:hover td{background:#eef4fc} .filters{display:flex;gap:16px;flex-wrap:wrap;margin:8px 0 12px;align-items:end}
.filters label{display:flex;flex-direction:column;font-size:12px;color:#52514e} select,input{font-size:14px;padding:3px}
.wrap{max-height:70vh;overflow:auto;border:1px solid #e1e0d9} .rec{background:#eef4fc;border-left:4px solid #2a78d6;padding:10px 14px;margin:10px 0}
.small{font-size:12px}
</style></head><body>
<h1>Momentum strategy: all combinations</h1>
<div class="muted">__SUBTITLE__</div>
__REC__
<h2>All combinations</h2>
<div class="muted small">Click a column header to sort. Filters combine. Score rank = mean Sharpe over 5 review schedules
(robust to which days the reviews fall on). Green = better, red = worse within the filtered rows.</div>
<div class="filters" id="filters"></div>
<div class="wrap"><table id="t"></table></div>
<div class="muted small" id="count"></div>
<h2>Average effect of each setting</h2>__BY__
<h2>Benchmarks (same period)</h2>__BENCH__
<h2>Column guide</h2>__GUIDE__
<script>
const DATA=__DATA__, COLS=__COLS__, FILTERS=__FILTERS__, LOWER_BETTER=__LOWER__, NUM=__NUM__;
let sortCol="score_rank", asc=true;
const f=document.getElementById("filters");
FILTERS.forEach(c=>{const vals=[...new Set(DATA.map(r=>r[c]))];const l=document.createElement("label");l.textContent=c;
 const s=document.createElement("select");s.id="f_"+c;s.innerHTML='<option value="">All</option>'+vals.map(v=>`<option>${v}</option>`).join("");
 s.onchange=draw;l.appendChild(s);f.appendChild(l)});
const tl=document.createElement("label");tl.textContent="max drawdown no worse than (%)";const ti=document.createElement("input");ti.type="number";ti.id="f_dd";ti.placeholder="e.g. -35";ti.oninput=draw;tl.appendChild(ti);f.appendChild(tl);
function color(c,v,lo,hi){if(!NUM.includes(c)||c==="score_rank"||hi===lo)return"";let x=(v-lo)/(hi-lo);if(LOWER_BETTER.includes(c))x=1-x;
 const r=Math.round(235-(235-27)*x),g=Math.round(104+(175-104)*x),b=Math.round(52+(122-52)*x);return`background:rgba(${r},${g},${b},0.22)`}
function draw(){let rows=DATA.filter(r=>FILTERS.every(c=>{const v=document.getElementById("f_"+c).value;return!v||String(r[c])===v}));
 const dd=parseFloat(document.getElementById("f_dd").value);if(!isNaN(dd))rows=rows.filter(r=>r["MaxDD_%"]>=dd);
 rows.sort((a,b)=>{const x=a[sortCol],y=b[sortCol];return(x>y?1:x<y?-1:0)*(asc?1:-1)});
 const rng={};NUM.forEach(c=>{const v=rows.map(r=>r[c]).filter(v=>v!==null);rng[c]=[Math.min(...v),Math.max(...v)]});
 let h="<thead><tr>"+COLS.map(c=>`<th onclick="srt('${c}')">${c}${c===sortCol?(asc?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>";
 rows.forEach(r=>{h+="<tr>"+COLS.map(c=>`<td style="${color(c,r[c],rng[c]?.[0],rng[c]?.[1])}">${r[c]??""}</td>`).join("")+"</tr>"});
 document.getElementById("t").innerHTML=h+"</tbody>";document.getElementById("count").textContent=rows.length+" of "+DATA.length+" combinations"}
function srt(c){if(sortCol===c)asc=!asc;else{sortCol=c;asc=c==="score_rank"||LOWER_BETTER.includes(c)}draw()}
draw();
</script></body></html>"""

GUIDE = {
    "score_rank": "1 = best mean Sharpe over the 5 review schedules",
    "CAGR_% / Sharpe / MaxDD_%": "main schedule (first review on the start date), 12 bps per side",
    "1cr_becomes_cr": "value of Rs 1 crore at the end",
    "CAGR_min/mean/max_schedules_%": "CAGR with the review days shifted 5 ways: a wide range means the result is luck",
    "MaxDD_worst_schedules_%": "worst drawdown among the 5 schedules",
    "CAGR_at_20bps_%": "same run with 20 bps per side (more realistic incl. slippage)",
    "CAGR_2015_2020_% / CAGR_2021_2026_%": "first vs second half: is the edge stable?",
    "worst_year_% / losing_years / worst_3y_CAGR_%": "pain: worst calendar year, years below zero, worst rolling 3 years",
    "Calmar": "CAGR / |max drawdown|",
    "*_after_tax / tax_paid_cr / tax_drag_pts": "same run paying Indian capital gains tax each financial year (STCG 20%, "
        "LTCG 12.5% above Rs 1.25 lakh, 4% cess, FIFO lots, loss set-off/carry-forward); tax_paid_cr = total tax on "
        "Rs 1 cr starting capital; tax_drag_pts = CAGR lost to tax",
    "market_exits / stop_exits": "trades closed by the market filter / by the stop",
    "max_stock_weight_% / avg_top_stock_weight_%": "concentration: the largest single stock's share of the portfolio "
        "(worst day / average day). Starts at 5% (1/20); winners are not trimmed, so it can grow",
}


def table_html(df: pd.DataFrame) -> str:
    """Plain HTML table for a small DataFrame."""
    return df.to_html(index=False, border=0, na_rep="")


def write_html(path, df, by, bench, idx, a, time_in_mkt):
    """Self-contained HTML report: recommendation, filterable table, setting averages, benchmarks."""
    hi = f"CAGR_at_{a.cost_bps_high:g}bps_%"
    cols = ["score_rank", "run", "lookback", "review_days", "stop_loss", "vol_filter", "market_filter",
            "CAGR_%", "Sharpe", "MaxDD_%", "1cr_becomes_cr", "CAGR_after_tax_%", "Sharpe_after_tax",
            "MaxDD_after_tax_%", "1cr_after_tax_cr", "tax_paid_cr", "tax_drag_pts", "CAGR_min_schedules_%", "CAGR_mean_schedules_%",
            "CAGR_max_schedules_%", "Sharpe_mean_schedules", "MaxDD_worst_schedules_%", hi,
            "CAGR_2015_2020_%", "CAGR_2021_2026_%", "worst_year_%", "best_year_%", "losing_years",
            "worst_3y_CAGR_%", "Calmar", "Vol_%", "trades", "win_rate_%", "avg_hold_days", "annual_turnover_x",
            "stop_exits", "market_exits", "max_stock_weight_%", "avg_top_stock_weight_%"]
    cols = [c for c in cols if c in df]
    num = [c for c in cols if c not in ("run", "lookback", "stop_loss", "vol_filter", "market_filter")]
    lower = ["Vol_%", "losing_years", "trades", "annual_turnover_x", "stop_exits", "market_exits", "tax_paid_cr",
             "tax_drag_pts", "max_stock_weight_%", "avg_top_stock_weight_%"]
    data = json.loads(df[cols].to_json(orient="records"))
    rec = pathlib.Path(path).with_name("recommendation.md")
    rec_html = ""
    if rec.exists():                                    # written by hand after reviewing the numbers
        import html
        txt = html.escape(rec.read_text())
        rec_html = '<div class="rec"><pre style="white-space:pre-wrap;font:inherit;margin:0">' + txt + "</pre></div>"
    rule = ("winners never trimmed; exit cash buys new entrants" if "reinvest" in df and df["reinvest"].iloc[0] ==
            "exits_only" else "all holdings reset to equal weight each review")
    vdef = {"tv_month": "TradingView Volatility 1M", "tv_week": "TradingView Volatility 1W",
            "std63": "63-day return std"}.get(df["vol_definition"].iloc[0] if "vol_definition" in df else "std63")
    sub = (f"Volatility filter: {vdef} · Reinvestment: {rule} · Nifty 250 TradingView data · {idx[0].date()} to {idx[-1].date()} ({len(idx) / 252:.1f} years) · "
           f"{len(df)} combinations · {a.cost_bps:g} bps per side · market filter in stocks {time_in_mkt:.0%} of days")
    out = (HTML.replace("__SUBTITLE__", sub).replace("__REC__", rec_html)
           .replace("__BY__", table_html(by)).replace("__BENCH__", table_html(bench))
           .replace("__GUIDE__", table_html(pd.DataFrame(GUIDE.items(), columns=["column", "meaning"])))
           .replace("__DATA__", json.dumps(data)).replace("__COLS__", json.dumps(cols))
           .replace("__FILTERS__", json.dumps(["lookback", "review_days", "stop_loss", "vol_filter", "market_filter"]))
           .replace("__LOWER__", json.dumps(lower)).replace("__NUM__", json.dumps(num)))
    pathlib.Path(path).write_text(out)


if __name__ == "__main__":
    main()
