# nse-momentum-backtest

Monthly cross-sectional momentum on Indian stocks (Nifty 500 universe): rank by 3-month return, hold the
top 20, keep holdings until they drop below rank 30. Includes trade logs, a Zerodha cost model, and the
experiments tried so far (stop-loss, lookback / review frequency, volatility filter), each reproducible
with one command.

**Results at a glance** (Option A data, 2021-10-01 to 2026-06-09, before tax):

| | CAGR | Sharpe | Max DD | Rs 1 cr becomes |
|---|---|---|---|---|
| Base strategy @ 40 bps/side (default) | 28.9% | 1.09 | -31.0% | 3.21 cr |
| Base strategy @ 12 bps/side (Zerodha charges only) | 33.2% | 1.22 | -29.3% | 3.72 cr |
| + volatility filter, drop top 10% (12 bps) | 42.5% | 1.67 | -25.6% | 5.08 cr |
| Buy and hold, same universe | 28.3% | 1.36 | -24.4% | 3.14 cr |

All figures carry survivorship bias and cover a short, mostly bullish period; see [Limitations](#limitations).
A 10-year test (2017-2026, incl. the 2020 crash) is in [section 6.6](#66-ten-year-test-yahoo-finance-data-2017-2026):
momentum still beat buy and hold, with deeper drawdowns (about -49%) and a larger survivorship bias.

> **Read this before trusting the numbers above.** Run on the companies that were *actually* in the Nifty 500
> in 2015, followed to 2026 including later bankruptcies and delistings
> ([section 6.9](#69-point-in-time-universe-the-2015-index-list-followed-to-2026)), the same strategy made
> **8.9% a year vs 14.5% for buy and hold** (2017-2026, 12 bps) and trailed the Nifty 500 index. Most of the
> headline return comes from survivorship bias. The volatility filter and a 200-day EMA market filter
> ([section 6.10](#610-market-filter-go-to-cash-below-the-200--100-day-ema)) lift it to about 15% a year.

![Dashboard overview: headline numbers and growth of Rs 1 crore vs buy and hold](docs/images/overview.png)
*The interactive dashboard (`streamlit run dashboard.py`); more screenshots in [Dashboard](#dashboard).*

---

## 1. Setup for a new developer

**Requirements:** Python 3.9 or newer, about 200 MB disk, macOS / Linux / Windows.

```bash
git clone https://github.com/amanpatial/nse-momentum-backtest.git && cd nse-momentum-backtest
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python -m pytest tests/        # no data or network needed; all 20 tests should pass
```

**Download the data, build the database and reproduce every result in this README** (about a minute
plus the download):
```bash
./run_all.sh                      # Windows: run the commands inside run_all.sh one by one
SKIP_BUILD=1 ./run_all.sh         # reuse an existing data/smallcap.duckdb
```
Expected check: `results/summary.json` shows `strategy_net.CAGR` = 0.2893.

**The data is downloaded automatically.** The price file `data/nifty500_5yr_data.csv` (55 MB, not in
the repo) comes from the MIT-licensed
[IITKGP Nifty500 dataset](https://huggingface.co/datasets/IITKGP/Nifty500_companies_5_years_data).
On the first run, `run_all.sh` downloads it and checks its SHA-256 against the exact file used for
these results, so you get identical numbers (a changed source file fails loudly instead). Later runs
reuse it. To fetch it on its own: `python pipeline.py download` (`--force` to re-download). Offline or
behind a proxy? Download it by hand from the link above ("Files and versions" tab) into `data/`.

**Open the dashboard (frontend)** to explore the results visually (details in [Dashboard](#dashboard)):
```bash
.venv/bin/streamlit run dashboard.py   # Windows: .venv\Scripts\streamlit run dashboard.py
```
Your browser opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

Notes:
- On macOS system Python you may see a `NotOpenSSLWarning` from urllib3. It's harmless; `run_all.sh`
  hides it with `PYTHONWARNINGS=ignore`.
- Not in git (see `.gitignore`): `.venv/`, everything in `data/` except `corp_actions.csv` (the price CSV and
  `smallcap.duckdb`), and `results/`. All of it is downloaded or regenerated.
- Default file locations are defined once in `paths.py`, so scripts work from any folder.
- Code must stay Python 3.9 compatible: modules using `X | None` hints need `from __future__ import annotations`.

### Dashboard

A visual view of the same results, in addition to the command line (Streamlit + Plotly, both in
`requirements.txt`).

**Run it:**
1. Make sure results exist: `./run_all.sh` (or `SKIP_BUILD=1 ./run_all.sh` if `data/smallcap.duckdb` is already built).
2. From the repo root, start the app:
   ```bash
   .venv/bin/streamlit run dashboard.py                      # macOS / Linux
   .venv\Scripts\streamlit run dashboard.py                  # Windows
   # or, with the venv activated:  streamlit run dashboard.py
   ```
3. The browser opens at http://localhost:8501 (open it by hand if it doesn't).
4. Stop with `Ctrl+C` in that terminal. After rerunning `./run_all.sh`, just refresh the page.

Options:
```bash
.venv/bin/streamlit run dashboard.py --server.port 8600       # use another port if 8501 is busy
.venv/bin/streamlit run dashboard.py --server.headless true   # don't auto-open a browser (e.g. on a server)
```

Troubleshooting:
- *"Some results are missing"* on a page: run `./run_all.sh` first.
- *"data/smallcap.duckdb not found"* on **Run a backtest**: build the database with `./run_all.sh`.
- `ModuleNotFoundError: streamlit` / `plotly`: run `pip install -r requirements.txt` inside `.venv`.
- A "install the Watchdog module" tip in the terminal is optional (only speeds up reloads after code edits).

**Pages:**
- **Overview:** headline numbers, growth of Rs 1 cr, drawdowns, monthly-return heatmap, yearly returns
  (base strategy @ 40 bps or volatility filter @ 12 bps).
- **Trades:** filter any trade log by stock, exit reason and date; P&L distribution, holding period vs
  return, best/worst stocks; download the filtered CSV.
- **Experiments:** costs, volatility-filter heatmap, stop-loss, lookback / review-frequency variants.
- **Experiments** also has a live **Market filter (EMA)** tab: no filter vs 200 / 100-day EMA, checked daily
  or monthly, with a chart of when the strategy was in cash (section 6.10).
- **Segments:** the strategy run separately on large, mid and small caps, each against buy and hold of the
  same segment; switch between official NSE lists and a point-in-time liquidity rank (see section 6.7).
- **vs Nifty 500:** daily out/under-performance against the Nifty 500 index: growth, relative performance,
  rolling 1-year gap, up-day vs down-day behaviour, daily-gap histogram, monthly heatmap (section 6.8).
- **Run a backtest:** change lookback, portfolio size, buffer, cost, liquidity, volatility filter,
  market-cap segment and market filter, and rerun `backtest.run()` (a few seconds), compared with the
  default rules.

The dashboard only reads `results/` and the database; it never changes them. Follows your light/dark theme.
A **Dataset** selector in the sidebar switches every page between the three datasets: main (2021-2026),
10-year (2017-2026, `DATASET=10y ./run_all.sh`, section 6.6) and point-in-time 2015 list (2015-2026,
`DATASET=pit2015 ./run_all.sh`, section 6.9).

**Screenshots:**

| Overview: headline numbers, growth of Rs 1 cr | Monthly returns heatmap |
|---|---|
| ![Overview page](docs/images/overview.png) | ![Monthly returns heatmap](docs/images/monthly-returns.png) |
| **Trades:** filters, P&L distribution, holding period vs return | **Experiments:** volatility-filter grid |
| ![Trades page](docs/images/trades.png) | ![Volatility-filter heatmap](docs/images/experiments-volfilter.png) |
| **Experiments:** lookback & review-frequency variants | **Run a backtest:** custom rules vs defaults (here: vol filter 10%, 12 bps) |
| ![Lookback variants](docs/images/experiments-variants.png) | ![Run a backtest page](docs/images/run-backtest.png) |
| **Segments:** large / mid / small caps vs their own buy & hold | |
| ![Market-cap segments page](docs/images/segments.png) | |

## 2. Project layout

```
backtest.py, ingest.py, paths.py      core modules (strategy engine, data loading, file locations)
pipeline.py, export_trades.py, ...    command-line scripts (table below)
dashboard.py                          Streamlit dashboard
run_all.sh                            reproduces every result
data/                                 inputs + database (only corp_actions.csv is in git; see data/README.md)
tests/                                pytest tests (no data needed)
results/                              outputs of run_all.sh (not in git)
docs/images/                          dashboard screenshots used in this README
```

| File | What it does |
|---|---|
| `paths.py` | Default file locations (`data/...`, `results/`), relative to the repo root |
| `pipeline.py` | CLI: `download` the price data, `build-csv` / `build` the database, `check` data, run the main `backtest` |
| `ingest.py` | Price-data download (checksum-verified), data loading, NSE bhavcopy fetch, corporate-action adjustment, data checks |
| `universe.py` | Universe selection by market-cap rank (Option B) |
| `nifty500_downloader.py` | Optional: download ~10 years of Nifty 500 prices from Yahoo Finance into the CSV format `build-csv` reads (needs `pip install yfinance`; not used by `run_all.sh`) |
| `pit_universe.py` | Builds the point-in-time dataset: the 2015 Nifty 500 list, renamed tickers, Yahoo prices, delisted companies from NSE files (section 6.9) |
| `index_compare.py` | Daily out/under-performance vs the Nifty 500 index (section 6.8) |
| `backtest.py` | Strategy rules, volatility filter, benchmarks, stats; shared helpers (`signals`, `month_ends`, `stats_row`, `add_trade_pnl`) used by every other engine |
| `costs.py` | Zerodha delivery charges calculator (justifies `--cost-bps`) |
| `export_trades.py` | Trade log of the main backtest (one row per buy -> sell) |
| `stoploss_backtest.py` | Share-based engine (weights drift between reviews); optional fixed stop-loss |
| `variants.py` | Lookback (3M/6M/12M) x review frequency (month-end/30d/45d) comparison |
| `sweep.py` | Parameter sweeps: cost levels, volatility-filter grid |
| `run_all.sh` | Rebuilds the database and regenerates every result |
| `dashboard.py` | Interactive web dashboard over `results/` (see [Dashboard](#dashboard)) |
| `data/corp_actions.csv` | Reviewed split / bonus / demerger adjustments used for the Option A build |
| `tests/test_rules.py` | Selection rule (buffer band), volatility filter, market-cap segments, EMA market filter |
| `tests/test_csv_loader.py` | Single-CSV loader: split detection and adjustment, ticker cleanup |
| `tests/test_synthetic_pipeline.py` | End-to-end on synthetic NSE files: parse, rename, adjust, build, backtest |
| `tests/test_download.py` | Checksum-verified data download (offline, via local file URLs) |
| `tests/test_index_compare.py` | Strategy-vs-index day alignment and streak logic |

## 3. Strategy rules (`backtest.py`)

- **Signal:** trailing 3-month return (63 trading days) on adjusted close. No skip month.
- **Eligible:** priced on the review date, with 20-day average traded value >= Rs 0.5 cr.
- **Volatility filter (optional, off by default):** see [section 6.5](#65-volatility-filter).
- **Portfolio:** top 20, equal weight (5% each).
- **Review:** last trading day of each month.
- **Buffer:** a holding is kept while its rank is 1-30; sold only when rank > 30 (or no longer eligible).
  A new top-20 stock waits for a free slot.
- **Vacancies** are filled from the best-ranked stocks not already held.
- **Timing:** ranked on the review-day close; positions earn returns from the next trading day (no
  lookahead). Fill price = review-day close (mildly optimistic).
- **Reinvestment:** profits and losses are fully reinvested (weights are % of current equity, returns
  compound). Always 100% invested. Fractional shares.
- **Weights:** `backtest.py` holds exactly 5% every day (daily rebalancing, costs charged only at
  reviews). `stoploss_backtest.py` / `variants.py` hold real shares that drift between reviews; their
  no-stop baseline gives almost the same result (33.3% vs 33.2% CAGR at 12 bps).
- **Costs:** `--cost-bps` per side, charged on every rupee bought or sold. Default 40.

**Benchmarks** (in every main backtest output):
- **Buy and hold:** Rs 1 cr split equally across every stock priced at the start, never traded again, no costs.
- **Equal weight:** average daily return of all stocks (rebalanced daily, no costs).

## 4. Data

### Option A: IITKGP Nifty 500 CSV (Jun 2021 - Jun 2026), the headline results and sections 6.1-6.5
```bash
python pipeline.py build-csv --corp-actions data/corp_actions.csv   # reads data/nifty500_5yr_data.csv
python pipeline.py check                                           # lists remaining >30% daily moves
```
The CSV prices are **not** adjusted for splits, bonuses or demergers. How `data/corp_actions.csv` was made:
1. A plain `build-csv` writes `data/detected_actions.csv`: 12 suspected unadjusted splits (big overnight drop
   on high volume).
2. Each was checked against price and volume. ABFRL, CGCL, GPIL and TRENT were real corporate actions.
   The others (ADANIENT, CYIENT, INDUSINDBK, PFC, RBLBANK, RECLTD, ZEEL, all ~25% drops) were treated as
   genuine price falls, not splits.
3. `check` found three more that weren't flagged: MOTILALOFS, VEDL and TMPV.
4. Those 7 went into `data/corp_actions.csv`.

`--auto-adjust` applies every flagged row blindly (it writes `data/detected_actions.csv.apply.csv`). Don't use
it for these results; it wrongly "adjusts" the genuine price falls.

`corp_actions.csv` format: `symbol,ex_date,factor`. The factor multiplies prices **before** `ex_date`:
5-for-1 split = 0.2, 1:1 bonus = 0.5.

Optional: `--universe data/universe.csv` (column `symbol`) restricts to a subset, e.g. the lower half of the 500
by traded value, to approximate small caps.

### Option B: NSE bhavcopy 2015 to date (needs access to nsearchives.nseindia.com)
```bash
python pipeline.py universe --constituents nifty500_2016.csv      # ranks 251-600 -> data/universe.csv
python pipeline.py fetch --start 2015-01-01 --end 2026-11-20      # -> data/raw/
python pipeline.py build --universe data/universe.csv \
       --corp-actions data/corp_actions.csv --symbol-map symbol_map.csv
python pipeline.py check
```
Input files: `nifty500_2016.csv` (`symbol,mcap_cr`), `data/corp_actions.csv`, `symbol_map.csv` (`old,new`).

### Option C: Yahoo Finance, 10 years (optional, used only in section 6.6)
```bash
pip install yfinance
python nifty500_downloader.py --start 2016-11-22 --end 2026-11-22     # ~40 s -> data/nifty500_2016_2026.csv
DATASET=10y ./run_all.sh          # builds data/nifty500_10y.duckdb with the reviewed fixes -> results/10y/
```
Yahoo prices include dividends but still had unadjusted splits and glitches; `data/corp_actions_10y.csv`
and `data/bad_rows_10y.csv` hold the reviewed fixes (see section 6.6). Yahoo revises prices over time, so a
fresh download can differ slightly.

### Option D: point-in-time universe, the 2015 Nifty 500 list (used in sections 6.9 and 6.10)
```bash
pip install yfinance
python pit_universe.py            # ~45 s Yahoo + ~30 min NSE daily files the first time -> data/nifty500_pit2015_prices.csv
DATASET=pit2015 ./run_all.sh      # builds data/nifty500_pit2015.duckdb with the reviewed fixes -> results/pit2015/
```
The list is NSE's CNX 500 as published on 2015-03-25 (Internet Archive copy; no 2016/2017 copy survives).
All 500 companies are covered: 422 from Yahoo (58 under renamed tickers, via NSE's symbol-change file) and
78 delisted / merged / bankrupt ones from NSE's own daily bhavcopy files (Option B fetch, now run live for
2015-2026: 2,881 trading days). Reviewed fixes: `data/corp_actions_pit2015.csv` (29 splits, bonuses and
demergers, each with a reason; two marked ASSUMED) and `data/bad_rows_pit2015.csv` (stale quotes).

## 5. Command reference

**Main backtest:**
```bash
python pipeline.py backtest --out results/ [options]       # --db defaults to data/smallcap.duckdb
```

| Option | Default | Meaning |
|---|---|---|
| `--lookback` | 63 | Momentum lookback, trading days (126 = 6M, 252 = 12M) |
| `--skip` | 0 | Skip the most recent N days in the signal |
| `--top-n` | 20 | Portfolio size |
| `--buffer` | 30 | Holdings are sold only below this rank |
| `--min-adtv-cr` | 0.5 | Min 20-day average traded value, Rs crore |
| `--adtv-window` | 20 | Days for average traded value |
| `--cost-bps` | 40 | Cost per side, basis points |
| `--max-vol-pctile` | 1.0 | Volatility filter; 0.9 = drop the 10% most volatile, 1.0 = off |
| `--vol-window` | 63 | Trading days for volatility |
| `--vol-freq` | daily | `daily` or `weekly` returns for volatility |
| `--segment` | all | Trade only `large`, `mid` or `small` caps (benchmarks use the same segment) |
| `--segment-method` | official | `official` (today's NSE lists, needs `python pipeline.py segments`) or `liquidity` (point-in-time rank by traded value) |
| `--market-ema` | 0 | Market filter: hold cash while the index is below its N-day EMA (e.g. 200 or 100; 0 = off) |
| `--market-index` | nifty50 | Index for the filter: `nifty50` or `nifty500` (downloaded from Yahoo and cached in `data/`) |
| `--market-check` | daily | `daily` (act the day after any close across the EMA) or `monthly` (only at month-end reviews) |
| `--cash-rate` | 0.06 | Annual return on cash while out of the market |
| `--start` / `--end` | 2016-04-01 / none | Date range (first review is when data allows) |

Outputs in `--out`:
- `summary.json`: period; CAGR, vol, Sharpe, max drawdown for strategy (net and gross), buy and hold,
  equal weight; what Rs 1 cr becomes in each case; annual turnover.
- `daily_returns.csv`: daily `net`, `gross`, `bench`, `buy_hold` returns and `turnover`.
- `year_end_value_per_1cr.csv`: value of Rs 1 cr at each year-end for each approach.

**Other scripts** (all take `--db` (default `data/smallcap.duckdb`), `--cost-bps` (default 12), `--out`, and the three volatility options):

| Command | Extra options | Output |
|---|---|---|
| `python export_trades.py` | | trade log CSV |
| `python stoploss_backtest.py` | `--stops 0 0.20 0.25` | `results/stoploss/` |
| `python variants.py` | | `results/variants/` |
| `python sweep.py costs` | `--costs 12 20 40` | `results/sweeps/costs.csv` |
| `python sweep.py volfilter` | `--pctiles ... --windows ... --freqs ...` | `results/sweeps/volfilter.csv` |
| `python costs.py` | `--order 500000 --slippage-bps 9` | printed breakdown |
| `python index_compare.py` | `--max-vol-pctile`, `--refresh-index` | `results/index_compare/` (daily, yearly CSV + summary) |
| `python pipeline.py segments` | | `data/segments_nse.csv` (official large / mid / small lists) |
| `python pit_universe.py` | | `data/nifty500_pit2015_prices.csv` (Option D) |

## 6. Experiment log

All at 12 bps per side unless stated. Each section gives the exact command to reproduce it.

### 6.1 Costs: what to use for `--cost-bps`
```bash
python costs.py --order 500000 --slippage-bps 9
python sweep.py costs --costs 12 20 40
```
Zerodha delivery charges (zerodha.com/charges, checked 2026-11-21; update `RATES` in `costs.py` if they change):

| Charge | Rate | Side |
|---|---|---|
| Brokerage | Rs 0 | - |
| STT | 0.1% | Buy and sell |
| Stamp duty | 0.015% | Buy |
| NSE transaction charge | 0.00307% | Both |
| SEBI fee | Rs 10 per crore | Both |
| GST | 18% on transaction charge + SEBI fee | Both |
| DP charge | Rs 15.34 per stock sold | Sell |

- On a Rs 5 lakh order (5% of Rs 1 cr): buy Rs 594 (0.119%), sell Rs 534 (0.107%), round trip 0.226%.
  That's about **11 bps per side**.
- STT is Rs 1,000 of the Rs 1,128 and applies on every broker.
- The 0.002% figure in the Zerodha calculator is only the NSE transaction-charge line, not the total.
- Slippage vs the close is extra: about 5-10 bps for Nifty 500 stocks with Rs 5 L orders, 20-30 bps or
  more for real small caps or larger capital.

| `--cost-bps` | Meaning | CAGR | Sharpe | Max DD | Rs 1 cr becomes | Cost drag/yr |
|---|---|---|---|---|---|---|
| 12 | Zerodha charges only (best case) | 33.2% | 1.22 | -29.3% | 3.72 cr | 1.4% |
| 20 | Zerodha + ~9 bps slippage (recommended for Nifty 500) | 31.9% | 1.18 | -29.8% | 3.57 cr | 2.3% |
| 40 | Default (cautious, closer to real small caps) | 28.9% | 1.09 | -31.0% | 3.21 cr | 4.6% |
| - | Buy and hold, no costs | 28.3% | 1.36 | -24.4% | 3.14 cr | - |
| - | Equal-weight benchmark, no costs | 25.0% | 1.35 | -21.2% | 2.78 cr | - |

Value of Rs 1 cr at each year-end (40 bps): see `results/year_end_value_per_1cr.csv`. Momentum built its
lead in 2022-2024 (3.39 cr vs 2.96 cr for buy and hold at end-2024) and lost most of it in 2025.

**Tax is not modelled.** Turnover is about 11.6x a year, so almost all strategy gains are short-term (STCG
20%, paid every year). Buy and hold pays LTCG 12.5% only at exit. After tax, buy and hold likely wins
against the base strategy.

### 6.2 Trade log
```bash
python export_trades.py --cost-bps 12 --out results/trades.csv
python export_trades.py --cost-bps 12 --max-vol-pctile 0.9 --out results/trades_volfilter90.csv
```
Columns: `symbol, ranking_date, entry_rank, entry_3m_return_pct, buy_date, entry_price, exit_rank_date,
exit_rank, exit_reason, sell_date, exit_price, holding_days, gross_pnl_pct, net_pnl_pct`.
- Prices are adjusted closes on the ranking date; `buy_date`/`sell_date` are the next trading day.
- `exit_reason`: `rank > 30`, `ineligible (illiquid / unpriced / too volatile)`, or `OPEN` (marked at the last date).
- Trade P&L won't add up exactly to portfolio return (`backtest.py` holds fixed 5% weights daily).

| | Base | Vol filter 0.9 |
|---|---|---|
| Trades (closed) | 541 (521) | 647 (627) |
| Win rate | 51.6% | 55.2% |
| Avg net P&L (median) | +5.3% (+0.6%) | +5.6% (+1.4%) |
| Avg win / avg loss | +20.3% / -10.8% | +17.0% / -8.5% |
| Avg hold | 64 days | 54 days |

The edge comes from a few big winners (base best: JINDALSAW +183%, PGEL +157%, SUZLON +149%), not a high hit rate.

### 6.3 Stop-loss (rejected)
```bash
python stoploss_backtest.py --cost-bps 12 --stops 0 0.20 0.25 --out results/stoploss
```
- **Exit** when the day's low touches entry price x (1 - stop). Fill at the stop, or at the open if it gaps below.
- **Cash** from a stop stays idle until the next month-end review.
- **Re-entry:** a stopped stock can be bought again at a later review under the base rule (top 20, free slot).
- **Holdings** are real shares that drift between reviews; each review resets to equal weight.

| | No stop | 20% stop | 25% stop |
|---|---|---|---|
| CAGR | **33.3%** | 29.4% | 31.5% |
| Rs 1 cr becomes | **3.74 cr** | 3.27 cr | 3.51 cr |
| Sharpe | **1.21** | 1.14 | 1.18 |
| Max DD | -29.7% | **-27.7%** | -29.5% |
| Stop exits (gap fills) | - | 88 (13) | 41 (5) |
| Worst trade | -45.1% | **-26.4%** | -28.9% |
| Stop saved money / cost money | - | 34 / 48 | 11 / 30 |
| Avg stopped trade vs same trade with no stop | - | -20.4% vs -15.1% | -25.4% vs -21.8% |
| Stopped stocks bought back later | - | 46 | 22 |

**Conclusion:** stops hurt.
- Most stopped stocks recovered.
- The rank > 30 rule already exits stocks that keep falling.
- Stop cash sits idle until the next review.
- The only benefit is a smaller worst trade.

Output: `summary.csv` (includes the saved/cost analysis), `trades_<variant>.csv` (with `stop_price`,
`stop_fill`), `daily_returns.csv`, `year_end_value_per_1cr.csv`.

### 6.4 Lookback and review frequency
```bash
python variants.py --cost-bps 12 --out results/variants
```
- **Lookback:** 3M = 63, 6M = 126, 12M = 252 trading days.
- **Review:** every 30 or 45 calendar days (first trading day on/after).
- **Common start:** all variants start 2022-06-14 (first 12M signal), so the 3M month-end base shows 35.2% here.
- **Robustness check:** each N-day variant is rerun with its schedule shifted by N/3 and 2N/3 days.

| Variant | CAGR | Sharpe | Max DD | Rs 1 cr becomes | Avg hold | Turnover/yr | CAGR, shifted schedules |
|---|---|---|---|---|---|---|---|
| 3M month-end (base) | 35.2% | 1.31 | -29.7% | 3.19 cr | 63 d | 12.2x | - |
| 3M 30d | 39.8% | 1.43 | -29.7% | 3.69 cr | 66 d | 11.6x | 39.0-41.0% |
| 3M 45d | 48.0% | 1.63 | -24.4% | 4.61 cr | 77 d | 10.0x | 39.7-48.0% |
| 6M 30d | 38.1% | 1.36 | -29.5% | 3.52 cr | 97 d | 8.0x | 38.1-41.6% |
| 6M 45d | 44.4% | 1.54 | -26.1% | 4.19 cr | 112 d | 6.9x | 39.4-45.2% |
| 12M 30d | 39.0% | 1.40 | -34.6% | 3.61 cr | 146 d | 5.6x | 39.0-45.2% |
| 12M 45d | 46.8% | 1.61 | -32.5% | 4.46 cr | 161 d | 5.1x | 41.0-46.8% |
| Equal-weight benchmark | 31.6% | 1.71 | -21.2% | 2.92 cr | - | - | - |

**Conclusion:** no clear winner.
- Gaps between variants are about the same size as the effect of just shifting review dates.
- Robust finding: longer lookbacks trade far less (12M about 5x vs 3M about 12x turnover).
- 6M 45d is the most balanced.
- No variant beats the equal-weight benchmark on Sharpe or drawdown.

### 6.5 Volatility filter
On each review date, compute each stock's trailing annualised volatility over the last `--vol-window`
trading days (default 63, about 3 months):
- `--vol-freq daily` (default): std of the daily returns x sqrt(252).
- `--vol-freq weekly`: std of 5-trading-day returns x sqrt(52), using non-overlapping weeks that end on the
  review date (63 days -> 13 weeks, 126 -> 26). Smooths out single-day spikes such as circuit days.

Among the liquid stocks, drop those above the `--max-vol-pctile` percentile (0.9 = drop the 10% most
volatile), then rank the rest. A stock needs 80% of the window's data. A holding that fails the filter is
no longer eligible and is sold, like an illiquid one.

```bash
python pipeline.py backtest --out results/volfilter --cost-bps 12 --max-vol-pctile 0.9     # single run
python sweep.py volfilter --cost-bps 12                                                     # full grid
```

Full grid, all settings on the same period, 2021-12-01 to 2026-06-09 (126-day windows need 2 more months
of history). CAGR / Sharpe / Max DD; filter off = 33.3% / 1.22 / -29.3%:

| Drop most volatile | Daily, 63d | Daily, 126d | Weekly, 13 wk | Weekly, 26 wk |
|---|---|---|---|---|
| 5% | 39.1% / 1.46 / -27.8% | 38.5% / 1.42 / -26.8% | 38.2% / 1.41 / -27.9% | 40.3% / 1.44 / -27.4% |
| 10% | **42.2% / 1.65 / -25.6%** | 37.0% / 1.43 / -23.3% | 33.8% / 1.35 / -24.1% | 33.1% / 1.30 / -24.7% |
| 15% | 34.5% / 1.48 / -25.8% | 39.7% / 1.56 / -26.2% | 38.7% / 1.58 / **-20.7%** | 33.6% / 1.37 / -22.2% |
| 20% | 29.2% / 1.37 / -23.6% | 30.6% / 1.33 / -23.4% | 29.5% / 1.31 / -22.7% | 30.3% / 1.32 / -20.5% |
| 30% | 28.1% / 1.39 / -20.1% | 30.4% / 1.44 / -21.1% | 29.2% / 1.40 / -21.5% | 25.7% / 1.25 / -21.6% |
| 50% | 19.6% / 1.16 / -19.7% | 25.8% / 1.41 / -16.6% | 24.3% / 1.36 / -18.8% | 25.5% / 1.39 / -18.0% |

On its own full period (from 2021-10-01), daily 63d with 10% dropped gives 42.5% CAGR, Rs 1 cr -> 5.08 cr.
At 40 bps it gives 37.1% (vs 28.9% base).

**Conclusion:** dropping the 5-15% most volatile helps.
- Every 5-15% setting beats the base on CAGR, Sharpe and drawdown, with both windows and both frequencies.
- Dropping more cuts risk further but gives up return.
- Results jump between neighbouring settings (sample noise). Expect about 35-40%, not the 42% peak.
- Weekly is not better than daily.
- Turnover rises (about 14x vs 12x) because holdings that become too volatile are sold.
- The share-based engine agrees (`stoploss_backtest.py --stops 0 --max-vol-pctile 0.9`: 41.8%).
- Still off by default; recommended setting: `--max-vol-pctile 0.9 --vol-window 63 --vol-freq daily`.

### 6.6 Ten-year test (Yahoo Finance data, 2017-2026)

Same rules on 10 years of data (Option C), to see a full cycle including the 2018-19 small-cap slump and
the 2020 crash. Period 2017-03-01 to 2026-11-20 (9.5 years; the first review needs 3 months of history).

| | CAGR | Sharpe | Max DD | Rs 1 cr becomes |
|---|---|---|---|---|
| Base strategy @ 40 bps/side | 35.2% | 1.32 | -50.5% | 17.7 cr |
| Base strategy @ 12 bps/side | 39.5% | 1.45 | -48.7% | 23.9 cr |
| + volatility filter, drop top 10% (12 bps) | 39.5% | 1.61 | -41.8% | 23.9 cr |
| Buy and hold, same universe | 23.7% | 1.22 | -46.9% | 7.6 cr |
| Equal-weight benchmark | 24.9% | 1.31 | -46.0% | 8.3 cr |

Calendar-year returns, % (2017 and 2026 partial):

| | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|
| Base @ 12 bps | 107.3 | -3.3 | 9.5 | 13.7 | 106.4 | 31.0 | 94.6 | 39.7 | -2.1 | 33.3 |
| Vol filter @ 12 bps | 58.0 | -0.9 | 14.6 | 29.3 | 104.4 | 40.4 | 101.8 | 48.0 | -5.9 | 27.8 |
| Buy and hold | 45.4 | -11.7 | -2.4 | 32.9 | 76.0 | 7.9 | 53.7 | 37.5 | 0.5 | 12.9 |

What it shows:
- **Momentum held up over a full cycle**, beating buy and hold by about 12-16 points a year, but with
  real pain: the worst drawdown was about -49% (peak 17 Jan 2020, bottom 24 Mar 2020), versus -31% in
  the 4.6-year sample, plus flat or negative years (2018, 2019, 2025).
- **The volatility filter's value is clearer here:** the same CAGR with a smaller drawdown (-42% vs -49%)
  and a higher Sharpe (1.61 vs 1.45).
- **2017's +107% is genuine**, driven mainly by HEG and Graphite India in the graphite-electrode boom.

**Bigger survivorship bias, measured.** The universe is today's Nifty 500. Over the overlap with the
main dataset (2021-10-01 to 2026-06-09, 40 bps), this data gives 38.4% CAGR vs 28.9% on the main data.
Restricted to the 470 stocks both lists share, the two agree (30.5% vs 30.6%), so prices and fixes are
consistent. The gap comes from ~29 stocks in today's list but not the older one: stocks usually join the
index *after* rising, which momentum then "buys". Treat the 10-year returns as optimistic; an unbiased
test needs historical index membership.

**Data cleaning** (Yahoo "adjusted" prices are not clean):
- `data/corp_actions_10y.csv`: 6 of the reviewed fixes in `corp_actions.csv` are unadjusted in Yahoo too
  (CGCL, GPIL, MOTILALOFS, TRENT, VEDL, TMPV); plus the ABREL (2019) and HEG (2026) demergers.
- `data/bad_rows_10y.csv` (509 rows, each with a reason): INDIAMART Diwali-session prices at ~2x,
  a CDSL listing-day row missing a later bonus adjustment, and 13 stale-quote runs (zero volume, frozen
  price, e.g. J&KBANK / GVT&D / FSL for their first 67 days).
- After cleaning, every remaining one-day move beyond +-35% is a real event (2017 PSU-bank
  recapitalisation, 2020 crash, YESBANK rescue, ZEEL-Invesco).

Reproduce everything (database, all experiments, trade logs) after downloading the data (Option C):
`DATASET=10y ./run_all.sh` writes the full result set to `results/10y/`. In the dashboard, pick
**10 years** in the sidebar's *Dataset* selector to explore it (every page, including *Run a backtest*).

### 6.7 Market-cap segments

The strategy run on one size segment at a time (top 20 of that segment, sell below rank 30), each against
buy and hold **of the same segment**. Size can be classified two ways (dashboard: *Segments* page; CLI:
`--segment` / `--segment-method`):
- **Official NSE lists:** Large = Nifty 100, Mid = Nifty Midcap 150, Small = Nifty Smallcap 250
  (`data/segments_nse.csv`, from `python pipeline.py segments`). These are *today's* lists applied to the
  whole history, so they have look-ahead bias.
- **Point-in-time liquidity rank:** at each review, rank stocks by 20-day average traded value; top 100 =
  large, next 150 = mid, rest = small. Uses only data known on the day, but traded value is a proxy for size.

CAGR at 12 bps, no volatility filter (in brackets: buy and hold of the same segment):

| Segment | Main, official | Main, liquidity rank | 10-year, official | 10-year, liquidity rank |
|---|---|---|---|---|
| All stocks | 33.2% (28.3%) | 33.2% (28.3%) | 39.5% (23.7%) | 39.5% (23.7%) |
| Large cap | 35.2% (29.2%) | 20.2% (14.4%) | 32.5% (23.0%) | 19.4% (17.3%) |
| Mid cap | 27.0% (28.4%) | 28.3% (23.4%) | 26.0% (21.5%) | 37.9% (20.8%) |
| Small cap | 42.1% (29.4%) | 49.6% (38.6%) | 41.4% (25.4%) | 44.8% (32.3%) |

Max drawdown, small cap: -29.9% / -22.1% (main), -54.3% / -57.0% (10-year).

What it shows:
- **Small caps are where momentum works best**, under both methods and on both datasets, beating small-cap
  buy and hold by 11-16 points a year, but with the deepest 10-year drawdowns (about -55%).
- **Large caps are where the two methods disagree most** (35% vs 20% on the main data). Today's large-cap
  list contains stocks that *became* large by rising; the point-in-time rank does not know that in advance.
  Trust the liquidity-rank column for large caps.
- **Mid caps are the weakest** with the official lists (slightly below their buy and hold on the main data).

### 6.8 Strategy vs the Nifty 500 index, day by day

`python index_compare.py` (dashboard: *vs Nifty 500*) compares the strategy's daily returns, after costs,
with the Nifty 500 price index (Yahoo `^CRSLDX`, no dividends) on the same trading days. Yahoo's index
series misses 6 NSE sessions (e.g. 1 Jan, the 2025 Budget Saturday); those strategy days are folded into the
next index day so total return is preserved exactly (checked to 1e-9) instead of being dropped.

| 12 bps per side | Main (2021-2026) | 10-year (2017-2026) | Point-in-time 2015 list (2016-2026) |
|---|---|---|---|
| CAGR, strategy vs Nifty 500 | 33.4% vs 9.1% | 39.7% vs 12.7% | **11.3% vs 13.4%** |
| Max drawdown, strategy vs index | -29.3% vs -18.8% | -48.7% vs -38.3% | -71.6% vs -38.3% |
| Days beating the index | 54.9% | 54.7% | 50.8% |
| Beats the index on index-up / index-down days | 58.6% / 50.3% | 58.0% / 50.4% | 54.7% / 45.9% |
| Upside / downside capture | 141% / 118% | 133% / 110% | 120% / 124% |
| Beta / alpha a year / information ratio | 1.32 / +19.5% / 1.20 | 1.12 / +21.7% / 1.31 | 1.12 / -1.7% / 0.00 |
| Months / years beating the index | 60% / 5 of 6 | 63% / 8 of 10 | 50% / 6 of 11 |
| Worst stretch behind the index | -23% (Jan-Dec 2025, not recovered) | -25% (Jan-Jul 2020) | -68% (Jan 2018 - Feb 2023, not recovered) |

- The daily edge is small (wins ~55% of days; average win and loss both ~0.85%); it compounds.
- It comes from rising markets: on up days the strategy beats the index ~58% of the time and captures
  more of the gain; on down days it is a coin flip and falls more than the index (beta above 1).
- On the point-in-time universe the edge disappears: it beats the index on only half the days, captures
  more of the falls than the rises, and spent 2018-2023 falling 68% behind the index.
- The 10-year data includes dividends but the index does not (~1-1.5 pts/yr in the strategy's favour).

### 6.9 Point-in-time universe: the 2015 index list followed to 2026

Today's Nifty 500 list only contains survivors: of the 500 companies in the index on 2015-03-25, **only
215 are still in it**. The rest were renamed, merged, demoted or went bankrupt (DHFL, ABG Shipyard, Amtek
Auto, Jaiprakash Power...). This dataset (Option D) uses the 2015 list, fixed, with full 2015-2026 history.

Same period (2017-03-01 to 2026-11-20), same rules, 12 bps:

| | Today's list (10-year data) | 2015 list (point-in-time) |
|---|---|---|
| Momentum strategy | 39.5% CAGR, Sharpe 1.45, max DD -48.7% | **8.9% CAGR, Sharpe 0.46, max DD -71.6%** |
| + volatility filter (drop top 10%) | 39.5% / 1.61 / -41.8% | 15.5% / 0.76 / -58.3% |
| + 200-day EMA market filter, monthly | 40.0% / 1.65 / -24.6% | 14.1% / 0.71 / -52.9% |
| Buy and hold, same universe | 23.7% (max DD -46.9%) | 14.5% (max DD -54.6%) |

Calendar years, point-in-time, base @ 12 bps (strategy / buy and hold, %): 2016 21.2 / 16.1 · 2017 91.0 / 63.2 ·
2018 -17.1 / -19.3 · 2019 -30.8 / -10.8 · 2020 -15.9 / 23.2 · 2021 42.0 / 52.0 · 2022 -8.6 / 4.6 ·
2023 79.6 / 43.1 · 2024 24.7 / 24.4 · 2025 -12.7 / -1.2 · 2026 7.7 / 2.7 (2016 from April, 2026 to November).

What it shows:
- **Survivorship bias was most of the 10-year return** (39.5% -> 8.9%). No single day cost the portfolio more
  than 2%, so this is not a data glitch: the losses came gradually from distressed companies that were in
  the 2015 index (Jaiprakash Power, Jaiprakash Infratech, RattanIndia Power, GTL Infra, KSK, Simplex Infra,
  Hubtown, Amtek's Castex). Their bear-market bounces, on heavy volume, looked like momentum; the strategy
  bought them and they kept falling. Today's list hides them because none survived.
- **The filters help most here**: dropping the most volatile stocks or going to cash below the 200-day EMA
  roughly matches buy and hold (14-15% a year) with smaller drawdowns.
- **The truth is between the two columns.** A fixed 2015 list never adds new companies (later IPOs and
  companies that grew into the index), which biases it *down*, just as today's list biases results *up*.
  An exact test needs the index membership updated every six months (NSE rebalances in March and
  September); only the 2015, 2018 and 2019 lists survive in the Internet Archive.

Data notes: 422 companies from Yahoo, 78 from NSE bhavcopies (raw prices, adjusted with the reviewed
fixes). Yahoo has no real prices for J&K Bank, FSL and HCL Infosystems before 2017 (placeholder quotes,
dropped). Two adjustments are judgment calls, marked ASSUMED in `data/corp_actions_pit2015.csv`: DHFL
2015-09-09 (price halved on normal volume, treated as a 1:1 bonus) and Aditya Birla Nuvo 2016-01-20.

Reproduce: Option D, then `python index_compare.py --db data/nifty500_pit2015.duckdb --out results/pit2015/index_compare`
for the index comparison. In the dashboard, pick the **2015 index list** dataset.

### 6.10 Market filter: go to cash below the 200 / 100-day EMA

Sell everything and hold cash (earning `--cash-rate`, default 6% a year, about an FD / liquid-fund rate)
while the index closes below its EMA; buy the current momentum picks back when it closes above. Exits and
re-entries pay the normal trading cost; benchmarks stay fully invested. Signal index Nifty 50 by default.

CAGR / max drawdown at 12 bps:

| Rule | Main (2021-2026) | 10-year (2017-2026) | Point-in-time 2015 list | Switches a year |
|---|---|---|---|---|
| No filter | 33.2% / -29.3% | 39.5% / -48.7% | 11.3% / -71.6% | 0 |
| 200 EMA, checked daily | 31.5% / -22.4% | 36.0% / -36.6% | 10.6% / -61.8% | 7-8 |
| 100 EMA, checked daily | 28.7% / -21.3% | 36.7% / -29.1% | 13.6% / -50.5% | 14-16 |
| **200 EMA, checked monthly** | **33.6% / -23.6%** | **40.0% / -24.6%** | **15.3% / -52.9%** | ~1.5 |
| 100 EMA, checked monthly | 33.5% / -18.0% | 36.5% / -37.9% | 12.5% / -65.0% | ~3 |

- **The filter reliably cuts drawdowns** (every version, every dataset) and improves the Sharpe ratio.
- **Daily checks whipsaw**: 7-16 round trips a year when the index hovers around its EMA, 40-90% more
  turnover, and 2-4.5 points less CAGR on the survivorship-biased data.
- **200-day EMA checked at the monthly review is the most consistent**: no loss of return, much smaller
  drawdowns, and the best result on the point-in-time data (15.3% vs 11.3%). The 100-day EMA is less stable.
- Caveats: on the 10-year data the improvement leans heavily on one exit (2 Mar 2020, just before the COVID
  crash); with the Nifty 500 as the signal instead of the Nifty 50, CAGR is 4-5 points lower on the biased
  data; about 1.5 points a year of the benefit is the cash interest.

Reproduce: `python pipeline.py backtest --market-ema 200 --market-check monthly --cost-bps 12 --out results/mf200m`
(dashboard: *Experiments -> Market filter (EMA)*, or *Run a backtest*).

### 6.11 Ideas not yet tested
- Capital gains tax (STCG 20% on realized strategy gains each year, LTCG 12.5% on buy and hold at exit).
- Trailing stop-loss.
- Next-day open fills instead of ranking-day close.
- Index membership updated every six months (true point-in-time universe; needs historical index changes).
- An "exclude distressed stocks" rule (e.g. minimum price or a debt / profitability screen), suggested by
  the point-in-time losses in section 6.9.

## Limitations
- Option A universe is today's Nifty 500, so stocks that dropped out are missing (survivorship bias flatters
  results). Section 6.9 measures it: on the 2015 index list the strategy makes ~9% a year instead of ~40%.
- Short sample (~4.6 years, mostly a bull market). The 10-year test (section 6.6) covers a full cycle but
  uses today's index list, so its survivorship bias is larger.
- The point-in-time dataset (section 6.9) holds the 2015 list fixed and never adds new companies, which
  biases it the other way.
- Fills at the ranking-day close; capital gains tax not modelled; flat cost for every stock and trade size.
- Delisted stocks: returns after the last trading day count as 0 (optimistic).
- Benchmarks are equal-weight / buy-and-hold of the same universe, not Nifty Smallcap 250 TRI.
- Traded value in Option A is close x volume (proxy).
- Option B was run live for 2015-2026 (section 6.9); NSE occasionally stalls (the fetch retries) and some 2020
  legacy files use a 2-digit year (handled).

## License

[MIT](LICENSE) © 2026 Aman Patial. Research code for educational use, not investment advice.
