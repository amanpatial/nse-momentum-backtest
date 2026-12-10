# data/

Inputs and the database for the backtest. Only `corp_actions.csv` (and this README) are in git;
everything else is downloaded or rebuilt, so the folder looks almost empty on GitHub.

| File | In git? | Where it comes from |
|---|---|---|
| `corp_actions.csv` | yes | Hand-reviewed split / bonus / demerger fixes (see main README, section 4) |
| `nifty500_5yr_data.csv` | no (55 MB) | Downloaded automatically by `./run_all.sh` (checksum-verified) |
| `smallcap.duckdb` | no (~90 MB) | Built by `./run_all.sh` from the CSV |
| `detected_actions.csv` | no | Written by every build: suspected unadjusted splits, for review |
| `raw/`, `universe.csv` | no | Only for the NSE bhavcopy route (Option B in the main README) |
| `nifty500_2016_2026.csv` | no (95 MB) | Optional 10-year Yahoo Finance prices: `python nifty500_downloader.py --start 2016-11-22` |
| `corp_actions_10y.csv` | yes | Reviewed fixes for the 10-year data: 6 reused from `corp_actions.csv` + ABREL, HEG demergers |
| `segments_nse.csv` | yes | Official large / mid / small cap lists (Nifty 100 / Midcap 150 / Smallcap 250) for the size filter; refresh with `python pipeline.py segments` (today's lists, dated in `as_of`) |
| `bad_rows_10y.csv` | yes | Reviewed bad rows dropped from the 10-year data (stale frozen quotes, mispriced sessions), with reasons |
| `nifty500_10y.duckdb`, `detected_actions_10y.csv` | no | Built from the 10-year CSV (command below) |
| `nifty500_list_2015-03-25.csv` | yes | The Nifty 500 (then CNX 500) as published on 2015-03-25, from the Internet Archive: the point-in-time universe |
| `nifty500_list_2015_symbolmap.csv` | yes | 2015 symbol -> current ticker (58 renamed), from NSE's symbol-change file |
| `corp_actions_pit2015.csv` | yes | Reviewed fixes for the point-in-time data: 29 splits / bonuses / demergers, each with a note (two marked ASSUMED) |
| `bad_rows_pit2015.csv` | yes | Stale quotes dropped from the point-in-time data, with reasons |
| `nifty500_2015list_2015_2026.csv` | no (~95 MB) | Yahoo prices for the 422 companies of the 2015 list it still has |
| `raw/` | no (~270 MB) | NSE daily bhavcopy zips, 2015-2026 (2,881 days), for the 78 delisted / merged companies |
| `nifty500_pit2015_prices.csv`, `nifty500_pit2015.duckdb` | no | Combined point-in-time prices (all 500 companies) and its database |
| `Nifty 250 Stock Data_ Jan 2015_Trading_View /` | no | TradingView daily exports, one CSV per stock (250 stocks of the 2015 list, A-M), added by hand (Option E) |
| `nifty250_tv_prices.csv`, `nifty250_tv.duckdb`, `detected_actions_nifty250tv.csv` | no | Built from the TradingView folder by `DATASET=nifty250tv ./run_all.sh` |
| `nifty50_index_2013.csv` | no | Nifty 50 closes from 2013 (Yahoo), for the 200-day EMA market filter in `grid.py` |
| `nifty500_index.csv`, `nifty50_index.csv` | no | Nifty 500 / Nifty 50 index closes from Yahoo, cached for the index comparison and the market filter |

## Get the data and rebuild

From the repo root run `./run_all.sh`. On the first run it downloads `nifty500_5yr_data.csv` from the
[IITKGP Nifty500 dataset](https://huggingface.co/datasets/IITKGP/Nifty500_companies_5_years_data)
(MIT license), verifies its SHA-256, then builds `smallcap.duckdb` and `detected_actions.csv` here and
writes every result to `results/`.

- Download only: `python pipeline.py download` (skips if a verified copy exists; `--force` re-downloads).
- Offline / proxy: download the file by hand ("Files and versions" tab on the link above) and save it
  here as `data/nifty500_5yr_data.csv`; `run_all.sh` then uses it as is.
- The pinned URL and checksum live in `ingest.py` (`PRICES_URL`, `PRICES_SHA256`).

Optional 10-year database (separate from the default one):
```bash
DATASET=10y ./run_all.sh     # builds data/nifty500_10y.duckdb with the reviewed fixes, all results -> results/10y/
```
Then pick **10 years** in the dashboard's sidebar *Dataset* selector.
It uses today's Nifty 500 list, so survivorship bias is larger than in the default 4.6-year data.

Optional point-in-time database (the 2015 index list followed to 2026; README section 6.9):
```bash
python pit_universe.py            # ~45 s Yahoo + ~30 min NSE files the first time
DATASET=pit2015 ./run_all.sh      # -> data/nifty500_pit2015.duckdb, results/pit2015/
```
Then pick **2015 index list** in the dashboard's sidebar *Dataset* selector.

Default locations are set in `paths.py`; change them there if you keep the data elsewhere.
