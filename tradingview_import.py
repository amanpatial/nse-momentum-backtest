"""Convert a folder of TradingView daily exports into the standard price CSV used by build-csv.

Usage: python tradingview_import.py --src "data/Nifty 250 Stock Data_ Jan 2015_Trading_View " \
           --out data/nifty250_tv_prices.csv --start 2014-01-01

Each input file is one stock, named like "NSE_DLY_ABB, 1D.csv" or "BSE_DLY_GITANJALI, 1D.csv",
with columns time,open,high,low,close,Volume. TradingView prices are split/bonus-adjusted (not
dividend-adjusted). Output columns: Date,Ticker,Open,High,Low,Close,Volume. Tickers keep the file's
symbol; "_" in a symbol becomes "-" (BAJAJ_AUTO -> BAJAJ-AUTO, as NSE writes it).
Rows before --start are dropped (keep about a year before the first trade so 12-month signals exist).
"""
from __future__ import annotations
import argparse
import pathlib
import re

import pandas as pd

NAME = re.compile(r"^(NSE|BSE)_DLY_(.+), 1D\.csv$")


def read_one(path: pathlib.Path) -> pd.DataFrame:
    """One TradingView file -> standard columns, rows with a missing or non-positive close removed."""
    m = NAME.match(path.name)
    if not m:
        raise ValueError(f"unexpected file name: {path.name}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["ticker"] = m.group(2).replace("_", "-")
    df = df[df["close"] > 0].dropna(subset=["close"])
    return df[["date", "ticker", "open", "high", "low", "close", "volume"]]


def main():
    """CLI: read every TradingView file in --src and write one combined CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of TradingView '*, 1D.csv' files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2014-01-01", help="drop rows before this date")
    a = ap.parse_args()
    files = sorted(pathlib.Path(a.src).glob("*, 1D.csv"))
    df = pd.concat([read_one(f) for f in files], ignore_index=True)
    df = df[df["date"] >= pd.Timestamp(a.start)]
    df = df.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"])
    df.columns = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
    df.to_csv(a.out, index=False)
    print(f"{len(files)} files -> {df['Ticker'].nunique()} tickers, {len(df)} rows, "
          f"{df['Date'].min().date()} to {df['Date'].max().date()} -> {a.out}")


if __name__ == "__main__":
    main()
