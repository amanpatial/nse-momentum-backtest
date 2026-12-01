"""Point-in-time universe: the Nifty 500 as listed on 2015-03-25, followed to 2026 whatever happened later.

Usage: python pit_universe.py            (needs internet; ~45 s Yahoo + ~30 min NSE files the first time)

Removes most survivorship bias: instead of today's index list, it uses the list NSE published on
2015-03-25 (then "CNX 500"; Internet Archive copy, since NSE only serves the current list) and keeps those
500 companies fixed. Steps:
  1. list     : the archived 2015 list -> data/nifty500_list_2015-03-25.csv            (in git)
  2. symbols  : old -> current tickers via NSE's symbol-change file (58 renamed)
                -> data/nifty500_list_2015_symbolmap.csv                                  (in git)
  3. yahoo    : daily OHLCV for the current tickers via nifty500_downloader.py (422 of 500 found)
  4. nse      : the rest (delisted / merged / bankrupt, absent on Yahoo) from NSE's own daily bhavcopy
                files in data/raw/, following their renames; raw prices, splits fixed in the review files
  5. combine  : one CSV in the build-csv format -> data/nifty500_pit2015_prices.csv
Then: DATASET=pit2015 ./run_all.sh  (builds data/nifty500_pit2015.duckdb, results -> results/pit2015/).
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import subprocess
import sys

import pandas as pd

import ingest
import paths

LIST_URL = ("http://web.archive.org/web/20150325112154id_/"
            "http://www.nseindia.com/content/indices/ind_cnx500list.csv")
SYMBOLCHANGE_URL = "https://nsearchives.nseindia.com/content/equities/symbolchange.csv"
LIST_DATE = "2015-03-25"
START, END = "2015-03-26", "2026-11-28"
LIST_CSV = paths.DATA_DIR / "nifty500_list_2015-03-25.csv"
MAP_CSV = paths.DATA_DIR / "nifty500_list_2015_symbolmap.csv"
YAHOO_CSV = paths.DATA_DIR / "nifty500_2015list_2015_2026.csv"
OUT_CSV = paths.DATA_DIR / "nifty500_pit2015_prices.csv"


def get(url: str) -> str:
    """GET a text file (NSE needs browser-like headers)."""
    import requests
    r = requests.get(url, headers=ingest.HDRS, timeout=60)
    r.raise_for_status()
    return r.text


def step_list() -> pd.DataFrame:
    """The archived 2015-03-25 Nifty 500 (CNX 500) list, downloaded once."""
    if not LIST_CSV.exists():
        LIST_CSV.write_text(get(LIST_URL))
        print(f"saved {LIST_CSV}")
    df = pd.read_csv(LIST_CSV)
    df.columns = [c.strip() for c in df.columns]
    return df


def step_symbols(lst: pd.DataFrame) -> pd.DataFrame:
    """Map each 2015 symbol to its current one (following chains of renames after the list date)."""
    sc = pd.read_csv(io.StringIO(get(SYMBOLCHANGE_URL)))
    sc.columns = [c.strip() for c in sc.columns]
    sc["date"] = pd.to_datetime(sc["EFFECTIVE DATE"].str.strip(), format="%d-%b-%Y", errors="coerce")
    sc = sc[sc["date"] > LIST_DATE].sort_values("date")
    step = {o.strip(): (n.strip(), d) for o, n, d in zip(sc["OLD SYMBOL"], sc["NEW SYMBOL"], sc["date"])}
    rows = []
    for s in lst["Symbol"].str.strip():
        cur, chain, names = s, [], [s]
        while cur in step and len(chain) < 5:
            cur, d = step[cur]
            chain.append(f"{cur} ({d.date()})")
            names.append(cur)
        rows.append((s, cur, " -> ".join(chain), "|".join(names)))
    m = pd.DataFrame(rows, columns=["symbol_2015", "symbol_now", "renames", "all_symbols"])
    m.to_csv(MAP_CSV, index=False)
    print(f"{MAP_CSV}: {(m.symbol_2015 != m.symbol_now).sum()} renamed since {LIST_DATE}")
    return m


def step_yahoo(m: pd.DataFrame) -> pd.DataFrame:
    """Download the current tickers from Yahoo (skipped if the CSV already exists)."""
    if not YAHOO_CSV.exists():
        tmp = paths.DATA_DIR / "_pit2015_constituents.csv"
        pd.DataFrame({"Symbol": m["symbol_now"].unique()}).to_csv(tmp, index=False)
        subprocess.run([sys.executable, "nifty500_downloader.py", "--constituents", str(tmp), "--start", START,
                        "--end", END, "--out", str(YAHOO_CSV)], check=True, cwd=paths.ROOT)
        tmp.unlink()
    return pd.read_csv(YAHOO_CSV)


def step_nse(m: pd.DataFrame, have: set) -> pd.DataFrame:
    """Daily OHLCV for companies Yahoo lacks, from NSE bhavcopies (downloads missing files into data/raw)."""
    missing = m[~m["symbol_now"].isin(have)]
    alias = {a: r.symbol_now for r in missing.itertuples() for a in r.all_symbols.split("|")}
    ingest.fetch(dt.date.fromisoformat(START), dt.date.fromisoformat(END), str(paths.RAW_DIR), sleep=0.4)
    parts = []
    files = sorted(p for p in paths.RAW_DIR.iterdir() if p.suffix in (".zip", ".csv"))
    for i, p in enumerate(files):
        df = ingest.parse_file(p)
        df = df[df["symbol"].isin(alias)]
        if len(df):
            df = df.sort_values("volume", ascending=False).drop_duplicates(["date", "symbol"])
            parts.append(df.assign(Ticker=df["symbol"].map(alias)))
        if i % 500 == 0:
            print(f"  parsed {i}/{len(files)} NSE files", flush=True)
    nse = pd.concat(parts, ignore_index=True)
    nse = nse.sort_values("volume", ascending=False).drop_duplicates(["date", "Ticker"])   # rename overlap days
    out = pd.DataFrame({"Date": nse["date"].dt.strftime("%Y-%m-%d"), "Ticker": nse["Ticker"], "Open": nse["open"],
                        "High": nse["high"], "Low": nse["low"], "Close": nse["close"], "Volume": nse["volume"]})
    found = set(out["Ticker"])
    print(f"NSE files: {len(found)} of {missing['symbol_now'].nunique()} missing companies found; "
          f"still missing: {sorted(set(missing['symbol_now']) - found)}")
    return out.sort_values(["Ticker", "Date"])


def main():
    """CLI: build data/nifty500_pit2015_prices.csv from the 2015 list (steps in the module docstring)."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    lst = step_list()
    m = step_symbols(lst)
    yahoo = step_yahoo(m)
    nse = step_nse(m, set(yahoo["Ticker"]))
    allp = pd.concat([yahoo.assign(Source="yahoo"), nse.assign(Source="nse")], ignore_index=True)
    allp.drop(columns="Source").to_csv(OUT_CSV, index=False)
    src = allp.groupby("Source")["Ticker"].nunique().to_dict()
    print(f"wrote {OUT_CSV}: {len(allp):,} rows, {allp['Ticker'].nunique()} companies {src} of {len(lst)} in the "
          f"{LIST_DATE} list")


if __name__ == "__main__":
    main()
