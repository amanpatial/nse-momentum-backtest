"""Default file locations, built from the repo root so scripts work from any working directory.

Change a location here and every script, run_all.sh default and the dashboard follow.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
PRICES_CSV = DATA_DIR / "nifty500_5yr_data.csv"        # downloaded input (Option A), not in git
CORP_ACTIONS = DATA_DIR / "corp_actions.csv"           # reviewed split/bonus fixes, in git
DETECTED_ACTIONS = DATA_DIR / "detected_actions.csv"   # written by the build, for review
NIFTY50_TV_CSV = DATA_DIR / "external" / "nifty50_tradingview.csv"   # user-supplied TradingView export, not in git
DB = DATA_DIR / "smallcap.duckdb"                      # built by the pipeline, not in git
RAW_DIR = DATA_DIR / "raw"                             # NSE bhavcopy downloads (Option B)
UNIVERSE_CSV = DATA_DIR / "universe.csv"               # selected universe (Option B)
SEGMENTS_CSV = DATA_DIR / "segments_nse.csv"           # official large/mid/small lists, in git

RESULTS_DIR = ROOT / "results"                         # everything run_all.sh writes

# Optional 10-year Yahoo dataset (DATASET=10y ./run_all.sh; README section 6.6)
DB_10Y = DATA_DIR / "nifty500_10y.duckdb"
RESULTS_10Y_DIR = RESULTS_DIR / "10y"

# Point-in-time dataset: the 2015-03-25 Nifty 500 list followed to 2026 (pit_universe.py; README section 6.9)
DB_PIT2015 = DATA_DIR / "nifty500_pit2015.duckdb"
RESULTS_PIT2015_DIR = RESULTS_DIR / "pit2015"

# Nifty 250 (TradingView export): 250 stocks of the 2015 Nifty 500 list, Jan 2014-Dec 2026 (README section 6.12)
TV250_SRC = DATA_DIR / "Nifty 250 Stock Data_ Jan 2015_Trading_View "   # folder of TradingView CSVs (one per stock)
PRICES_TV250 = DATA_DIR / "nifty250_tv_prices.csv"     # built by tradingview_import.py
DB_TV250 = DATA_DIR / "nifty250_tv.duckdb"
RESULTS_TV250_DIR = RESULTS_DIR / "nifty250tv"
NIFTY50_2013 = DATA_DIR / "nifty50_index_2013.csv"
# Same 250 TradingView stocks with history from 2004 (Run a backtest from 2005; README section 6.15)
PRICES_TV250_LONG = DATA_DIR / "nifty250_tv_long_prices.csv"
DB_TV250_LONG = DATA_DIR / "nifty250_tv_long.duckdb"
RESULTS_TV250_LONG_DIR = RESULTS_DIR / "nifty250tv_long"
# World equity indices (TradingView exports, no volume): built by world_import.py, backtested in the dashboard
WORLD_SRC = DATA_DIR / "International Index data"      # folder of TradingView "*, 1D.csv" index files (+ other files)
PRICES_WORLD = DATA_DIR / "world_indices_prices.csv"
DB_WORLD = DATA_DIR / "world_indices.duckdb"
PRICES_WORLD_USD = DATA_DIR / "world_indices_usd_prices.csv"   # same indices in US dollars (Yahoo FX, fx.py)
DB_WORLD_USD = DATA_DIR / "world_indices_usd.duckdb"
WORLD_LIST = DATA_DIR / "world_indices_list.csv"       # ticker, country, currency, dates, cleaning notes
RESULTS_WORLD_DIR = RESULTS_DIR / "world"
