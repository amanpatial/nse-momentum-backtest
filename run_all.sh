#!/usr/bin/env bash
# Rebuild the database and regenerate every result in the README.
# Usage: ./run_all.sh                  main dataset (Option A, 2021-2026) -> results/      (about a minute)
#        DATASET=10y ./run_all.sh      10-year Yahoo dataset (Option C)   -> results/10y/
#        DATASET=pit2015 ./run_all.sh  2015 index list, 2015-2026 (Option D) -> results/pit2015/
#        DATASET=nifty250tv ./run_all.sh  Nifty 250 TradingView export, 2015-2026 -> results/nifty250tv/
#        DATASET=nifty250tv_long ./run_all.sh  same stocks with history from 2004 -> results/nifty250tv_long/
#                                      (also runs the 144-run parameter grid, grid.py)
#        SKIP_BUILD=1 ./run_all.sh     reuse the existing database (works with any dataset)
# Inputs and the databases live in data/ (same defaults as paths.py). All datasets show in the dashboard.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"
export PYTHONWARNINGS=ignore     # hides the urllib3/LibreSSL warning on macOS system Python

case "${DATASET:-main}" in
  main)
    CSV=data/nifty500_5yr_data.csv; DB=data/smallcap.duckdb; OUT=results
    BUILD_ARGS=(--corp-actions data/corp_actions.csv) ;;
  10y)
    CSV=data/nifty500_2016_2026.csv; DB=data/nifty500_10y.duckdb; OUT=results/10y
    BUILD_ARGS=(--corp-actions data/corp_actions_10y.csv --drop-rows data/bad_rows_10y.csv
                --detected-out data/detected_actions_10y.csv) ;;
  pit2015)
    CSV=data/nifty500_pit2015_prices.csv; DB=data/nifty500_pit2015.duckdb; OUT=results/pit2015
    BUILD_ARGS=(--corp-actions data/corp_actions_pit2015.csv --drop-rows data/bad_rows_pit2015.csv
                --detected-out data/detected_actions_pit2015.csv) ;;
  nifty250tv)
    CSV=data/nifty250_tv_prices.csv; DB=data/nifty250_tv.duckdb; OUT=results/nifty250tv
    BUILD_ARGS=(--detected-out data/detected_actions_nifty250tv.csv) ;;   # TradingView is split-adjusted;
                                                                          # all 16 flags reviewed: real moves
  nifty250tv_long)
    CSV=data/nifty250_tv_long_prices.csv; DB=data/nifty250_tv_long.duckdb; OUT=results/nifty250tv_long
    BUILD_ARGS=(--corp-actions data/corp_actions_nifty250tv_long.csv
                --detected-out data/detected_actions_nifty250tv_long.csv) ;;   # 1 assumed split (Ballarpur 2008)
  *) echo "Unknown DATASET=${DATASET} (use main, 10y, pit2015, nifty250tv or nifty250tv_long)"; exit 1 ;;
esac

echo "== self-tests"
$PY tests/test_rules.py
$PY tests/test_csv_loader.py

if [ -z "${SKIP_BUILD:-}" ]; then
  if [ ! -f "$CSV" ]; then
    if [ "${DATASET:-main}" = "pit2015" ]; then
      echo "Missing $CSV. Build it first (needs yfinance; ~30 min the first time): $PY pit_universe.py"
      exit 1
    fi
    if [ "${DATASET:-main}" = "nifty250tv" ] || [ "${DATASET:-main}" = "nifty250tv_long" ]; then
      TV_START=2014-01-01; [ "${DATASET}" = "nifty250tv_long" ] && TV_START=2004-01-01
      echo "== convert the TradingView export (data/Nifty 250 Stock Data_ Jan 2015_Trading_View /) from $TV_START"
      $PY tradingview_import.py --src "data/Nifty 250 Stock Data_ Jan 2015_Trading_View " --out "$CSV" --start "$TV_START"
    elif [ "${DATASET:-main}" = "10y" ]; then
      echo "Missing $CSV. Download it first (needs pip install yfinance, ~40 s):"
      echo "  $PY nifty500_downloader.py --start 2016-11-22 --end 2026-11-22"
      exit 1
    else
      echo "== download price data (Hugging Face, ~55 MB, checksum-verified)"
      $PY pipeline.py download --out "$CSV" || { echo "Download failed: get $CSV by hand (see data/README.md)"; exit 1; }
    fi
  fi
  echo "== build database $DB (reviewed fixes: ${BUILD_ARGS[*]})"
  $PY pipeline.py build-csv --csv "$CSV" --db "$DB" "${BUILD_ARGS[@]}"
  $PY pipeline.py check --db "$DB"
fi

echo "== main backtest (40 bps, rules as in README)"
BT_START=(); [ "${DATASET:-main}" = "nifty250tv_long" ] && BT_START=(--start 2005-01-01)
$PY pipeline.py backtest --db "$DB" --out "$OUT/" ${BT_START[@]+"${BT_START[@]}"}

echo "== cost sensitivity + volatility-filter grid"
$PY sweep.py costs --db "$DB" --out "$OUT/sweeps"
$PY sweep.py volfilter --db "$DB" --cost-bps 12 --out "$OUT/sweeps"

echo "== volatility filter, recommended setting (drop top 10%, daily, 63d)"
$PY pipeline.py backtest --db "$DB" --out "$OUT/volfilter" --cost-bps 12 --max-vol-pctile 0.9

echo "== trade logs"
$PY export_trades.py --db "$DB" --cost-bps 12 --out "$OUT/trades.csv"
$PY export_trades.py --db "$DB" --cost-bps 12 --max-vol-pctile 0.9 --out "$OUT/trades_volfilter90.csv"

echo "== stop-loss test"
$PY stoploss_backtest.py --db "$DB" --cost-bps 12 --stops 0 0.20 0.25 --out "$OUT/stoploss"

echo "== lookback / review-frequency variants"
$PY variants.py --db "$DB" --cost-bps 12 --out "$OUT/variants"

if [ "${DATASET:-main}" = "nifty250tv" ]; then
  echo "== full parameter grid: 4 lookbacks x 3 reviews x 3 stops x vol filter x market filter (144 runs)"
  $PY grid.py --db "$DB" --cost-bps 12 --out "$OUT/grid"
  echo "== grid report: schedule + cost robustness for every combination (~8 min) -> $OUT/grid/report.html"
  $PY grid_report.py --db "$DB" --grid "$OUT/grid"
  echo "== same grid with the TradingView screener 'Volatility 1M' as the volatility measure -> $OUT/grid_tv1m/"
  $PY grid.py --db "$DB" --cost-bps 12 --vol-def tv_month --out "$OUT/grid_tv1m"
  $PY grid_report.py --db "$DB" --grid "$OUT/grid_tv1m"
fi

echo "== zerodha cost check"
$PY costs.py --order 500000 --slippage-bps 9

echo "Done. Results in $OUT/"
