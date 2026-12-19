"""NSE bhavcopy fetch, ingest and corporate-action adjustment into DuckDB.

Schema of table `ohlc`:
  date, symbol, isin, open, high, low, close, volume, turnover,
  adj_factor, adj_open, adj_high, adj_low, adj_close, adj_volume
`turnover` is traded value in INR. adj_* are back-adjusted for splits/bonuses.
"""

from __future__ import annotations
import datetime as dt
import hashlib
import io
import pathlib
import time
import urllib.request

import duckdb
import numpy as np
import pandas as pd

import paths

HDRS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64)",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}
KEEP_SERIES = {"EQ", "BE", "BZ"}  # BE/BZ matter: many small caps trade in T2T

LEGACY = {"SYMBOL": "symbol", "SERIES": "series", "OPEN": "open", "HIGH": "high",
          "LOW": "low", "CLOSE": "close", "TOTTRDQTY": "volume",
          "TOTTRDVAL": "turnover", "TIMESTAMP": "date", "ISIN": "isin"}
UDIFF = {"TckrSymb": "symbol", "SctySrs": "series", "OpnPric": "open",
         "HghPric": "high", "LwPric": "low", "ClsPric": "close",
         "TtlTradgVol": "volume", "TtlTrfVal": "turnover", "TradDt": "date",
         "ISIN": "isin"}
COLS = ["date", "symbol", "isin", "open", "high", "low", "close", "volume", "turnover"]


def url_for(d: dt.date) -> str:
    """NSE bhavcopy URL. UNTESTED from the build sandbox (NSE not reachable there);
    NSE switched to the UDiFF format around 8 Jul 2024, verify the cutover date."""
    if d < dt.date(2024, 7, 8):
        mon = d.strftime("%b").upper()
        return ("https://nsearchives.nseindia.com/content/historical/EQUITIES/"
                f"{d.year}/{mon}/cm{d:%d}{mon}{d.year}bhav.csv.zip")
    return ("https://nsearchives.nseindia.com/content/cm/"
            f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")


def fetch(start: dt.date, end: dt.date, out_dir: str, sleep: float = 0.7):
    """Download daily NSE bhavcopy zips into out_dir, skipping weekends, holidays and existing files."""
    import requests
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    miss_file = out / "_missing.txt"
    missing = set(miss_file.read_text().split()) if miss_file.exists() else set()
    s = requests.Session()
    s.headers.update(HDRS)
    s.get("https://www.nseindia.com", timeout=20)  # cookies
    d = start
    while d <= end:
        key = d.isoformat()
        dest = out / f"{d:%Y%m%d}.zip"
        if d.weekday() < 5 and not dest.exists() and key not in missing:
            for attempt in range(3):                 # NSE occasionally stalls: retry with backoff
                try:
                    r = s.get(url_for(d), timeout=30)
                    break
                except requests.exceptions.RequestException as e:
                    if attempt == 2:
                        raise RuntimeError(f"NSE request for {key} failed 3 times ({e}); rerun to resume") from e
                    time.sleep(5 * (attempt + 1))
            if r.status_code == 200 and r.content[:2] == b"PK":
                dest.write_bytes(r.content)
            elif r.status_code == 404:  # holiday / no file
                missing.add(key)
                miss_file.write_text("\n".join(sorted(missing)))
            elif r.status_code in (403, 429):
                raise RuntimeError(f"NSE blocked request on {key} ({r.status_code}); "
                                   "slow down or retry later")
            time.sleep(sleep)
        d += dt.timedelta(days=1)


def parse_file(p: pathlib.Path) -> pd.DataFrame:
    """Read one bhavcopy file (legacy or UDiFF layout) into standard columns, equity series only."""
    df = pd.read_csv(p, compression="zip" if p.suffix == ".zip" else None)
    df.columns = [c.strip() for c in df.columns]
    if "SYMBOL" in df.columns:
        df = df.rename(columns=LEGACY)
        raw = df["date"].str.strip()
        try:
            df["date"] = pd.to_datetime(raw, format="%d-%b-%Y")
        except ValueError:                                 # some 2020 files use a 2-digit year: 13-Jul-20
            df["date"] = pd.to_datetime(raw, format="%d-%b-%y")
    elif "TckrSymb" in df.columns:
        df = df.rename(columns=UDIFF)
        df["date"] = pd.to_datetime(df["date"])
    else:
        raise ValueError(f"Unrecognised bhavcopy layout: {p}")
    df["series"] = df["series"].str.strip()
    df["symbol"] = df["symbol"].str.strip()
    df = df[df["series"].isin(KEEP_SERIES)]
    return df[["series"] + COLS]


def read_raw(raw_dir: str) -> pd.DataFrame:
    """Parse every bhavcopy in raw_dir into one table with one row per symbol per day."""
    files = [p for p in sorted(pathlib.Path(raw_dir).iterdir()) if p.suffix in (".csv", ".zip")]
    df = pd.concat([parse_file(p) for p in files], ignore_index=True)
    # one row per symbol/day: keep the most traded series
    df = df.sort_values("volume", ascending=False).drop_duplicates(["date", "symbol"])
    return df[COLS].sort_values(["symbol", "date"]).reset_index(drop=True)


def apply_symbol_map(df: pd.DataFrame, map_csv: str | None) -> pd.DataFrame:
    """map_csv columns: old,new. Renames historical tickers to one stable symbol."""
    if map_csv:
        m = pd.read_csv(map_csv)
        df["symbol"] = df["symbol"].replace(dict(zip(m["old"], m["new"])))
    return df


def adjust(df: pd.DataFrame, ca_csv: str | None) -> pd.DataFrame:
    """Split/bonus-adjust OHLC prices and volume using a corporate actions file.
    corp_actions.csv columns: symbol,ex_date,factor.
    factor is the price multiplier applied to all dates BEFORE ex_date
    (5-for-1 split -> 0.2; 1:1 bonus -> 0.5; use the exchange's adjustment factor
    for rights/demergers)."""
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["adj_factor"] = 1.0
    if ca_csv:
        ca = pd.read_csv(ca_csv, parse_dates=["ex_date"])
        for sym, g in ca.groupby("symbol"):
            m = (df["symbol"] == sym).to_numpy()
            if not m.any():
                continue
            d = df.loc[m, "date"].to_numpy()
            f = np.ones(m.sum())
            for ex, fac in zip(g["ex_date"], g["factor"]):
                f[d < np.datetime64(ex)] *= fac
            df.loc[m, "adj_factor"] = f
    for c in ("open", "high", "low", "close"):
        df[f"adj_{c}"] = df[c] * df["adj_factor"]
    df["adj_volume"] = df["volume"] / df["adj_factor"]
    return df


def build_db(raw_dir, db_path, ca_csv=None, map_csv=None, universe_csv=None, parquet_path=None):
    """Build the DuckDB ohlc table from raw bhavcopies (rename, universe filter, split-adjust)."""
    df = read_raw(raw_dir)
    df = apply_symbol_map(df, map_csv)
    if universe_csv:
        keep = set(pd.read_csv(universe_csv)["symbol"])
        df = df[df["symbol"].isin(keep)]
    df = adjust(df, ca_csv)
    con = duckdb.connect(db_path)
    con.register("o", df)
    con.execute("create or replace table ohlc as select * from o")
    if parquet_path:
        con.execute(f"copy ohlc to '{parquet_path}' (format parquet)")
    n = con.execute("select count(*), count(distinct symbol), min(date), max(date) from ohlc").fetchone()
    con.close()
    return n


def checks(db_path):
    """Returns dict of DataFrames: suspicious returns, short histories, zero-volume days."""
    con = duckdb.connect(db_path, read_only=True)
    out = {
        "big_moves": con.execute("""
            with r as (select symbol, date,
                       adj_close / lag(adj_close) over (partition by symbol order by date) - 1 as ret
                       from ohlc)
            select * from r where abs(ret) > 0.30 order by abs(ret) desc limit 100""").df(),
        "coverage": con.execute("""
            select symbol, count(*) as days, min(date) as first, max(date) as last
            from ohlc group by 1 order by days""").df(),
        "zero_volume": con.execute("""
            select symbol, count(*) as zero_vol_days from ohlc
            where volume = 0 group by 1 order by 2 desc limit 50""").df(),
    }
    con.close()
    return out


# ---------- Loader for single-CSV datasets (e.g. IITKGP/Nifty500_companies_5_years_data) ----------
# Option A source: public, MIT-licensed. The SHA-256 pins the exact file behind every README result.
PRICES_URL = ("https://huggingface.co/datasets/IITKGP/Nifty500_companies_5_years_data"
              "/resolve/main/nifty500_5yr_data.csv")
PRICES_SHA256 = "74ad16d3135685880ccde748bffe58da0d13b255f190443a9f7a3b0200b648eb"


def sha256_of(path) -> str:
    """SHA-256 hex digest of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_prices_csv(dest=paths.PRICES_CSV, url: str = PRICES_URL, sha256: str = PRICES_SHA256,
                        force: bool = False) -> pathlib.Path:
    """Download the Option A price CSV to dest and verify its SHA-256; skip if a verified copy exists.
    Writes to dest + '.part' first and renames only after the checksum matches, so an interrupted or
    changed download never leaves a bad file in place. Raises RuntimeError on a checksum mismatch."""
    dest = pathlib.Path(dest)
    if dest.exists() and not force:
        if sha256_of(dest) == sha256:
            print(f"{dest} already present (checksum OK)")
            return dest
        raise RuntimeError(f"{dest} exists but its checksum does not match the pinned dataset. "
                           "Delete it or rerun with --force to download a fresh copy.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h, done, last_pct = hashlib.sha256(), 0, -10
    print(f"downloading {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nse-momentum-backtest"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            for chunk in iter(lambda: r.read(1 << 20), b""):
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                pct = int(done * 100 / total) if total else -1
                if pct >= last_pct + 10:
                    print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB ({pct}%)", flush=True)
                    last_pct = pct
        if h.hexdigest() != sha256:
            raise RuntimeError(f"checksum mismatch for {url}: got {h.hexdigest()}, expected {sha256}. "
                               "The source file may have changed; results would not match the README.")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    print(f"saved {dest} ({done / 1e6:.1f} MB, checksum OK)")
    return dest

# Columns: Date, Ticker, Open, High, Low, Close, Volume[, Notes]. No turnover, no adjustment info.
SPLIT_RATIOS = [1/2, 1/3, 1/4, 1/5, 1/10, 2/3, 3/4]  # price ratio on ex-date: splits, 1:1/2:1/1:2 bonuses


# Market indices from Yahoo Finance (price indices, no dividends), cached as data/<name>_index.csv
INDEX_TICKERS = {"nifty50": "^NSEI", "nifty500": "^CRSLDX",
                 # same indices with the full Yahoo history (Nifty 50 from Sep 2007, Nifty 500 from Sep 2005), for the
                 # long TradingView dataset; separate cache files so the 2015+ results of the other datasets don't move
                 "nifty50_long": "^NSEI", "nifty500_long": "^CRSLDX",
                 "india_vix": "^INDIAVIX"}   # India VIX (from Mar 2008), prices the Nifty put hedge (hedge.py)


def index_csv(name: str) -> pathlib.Path:
    """Local cache file for one index, e.g. data/nifty500_index.csv."""
    return paths.DATA_DIR / f"{name}_index.csv"


def load_nifty50_tv(name: str = "nifty50_long") -> pd.Series:
    """Nifty 50 daily closes from the TradingView export (data/external/nifty50_tradingview.csv, from 1990).
    Preferred over Yahoo: same closes, but Yahoo misses ~39 trading days since 2007 and starts only in Sep 2007.
    "nifty50" keeps the 2015+ window of the Yahoo cache it replaces (EMA warm-up from 2015, as before);
    "nifty50_long" returns the full history."""
    df = pd.read_csv(paths.NIFTY50_TV_CSV, usecols=["time", "close"], parse_dates=["time"])
    close = df.set_index("time")["close"].dropna().sort_index()
    close.index = close.index.normalize()
    close = close[~close.index.duplicated(keep="last")]
    if name == "nifty50":
        close = close.loc["2015-01-01":]
    return close.rename(name).rename_axis("date")


# World index database (world_import.py), local currency or US dollars:
# load_index("world:US S&P 500") / load_index("worldusd:Japan Nikkei 225"); "<prefix>equal_weight" = the average daily
# return of every index priced that day, as an index (rebased to 100)
WORLD_PREFIX, WORLD_USD_PREFIX = "world:", "worldusd:"
EQUAL_WEIGHT = "equal_weight"
WORLD_EQUAL_WEIGHT = WORLD_PREFIX + EQUAL_WEIGHT


def load_world_index(name: str) -> pd.Series:
    """Daily closes of one world index or of the equal-weight average (see WORLD_PREFIX), from the price CSV that
    world_import.py writes (data/world_indices_prices.csv, or data/world_indices_usd_prices.csv for "worldusd:")."""
    usd = name.startswith(WORLD_USD_PREFIX)
    src = paths.PRICES_WORLD_USD if usd else paths.PRICES_WORLD
    if not src.exists():
        raise FileNotFoundError(f"{src} not found: run `python world_import.py`")
    df = pd.read_csv(src, usecols=["Date", "Ticker", "Close"], parse_dates=["Date"])
    px = df.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    ticker = name.split(":", 1)[1]
    if ticker == EQUAL_WEIGHT:
        close = 100 * (1 + px.pct_change(fill_method=None).mean(axis=1).fillna(0.0)).cumprod()
    else:
        if ticker not in px:
            raise ValueError(f"unknown world index {ticker!r}")
        close = px[ticker].dropna()
    return close.rename(name).rename_axis("date")


def load_index(name: str = "nifty500", refresh: bool = False) -> pd.Series:
    """Daily closes of an index ("nifty50" or "nifty500") from the local cache; download if missing or refresh.
    Needs yfinance for the download (pip install yfinance). Names starting with "world:" read the world index
    database instead (load_world_index)."""
    if name.startswith((WORLD_PREFIX, WORLD_USD_PREFIX)):
        return load_world_index(name)
    if name not in INDEX_TICKERS:
        raise ValueError(f"index must be one of {list(INDEX_TICKERS)}, got {name!r}")
    if name in ("nifty50", "nifty50_long") and paths.NIFTY50_TV_CSV.exists():
        return load_nifty50_tv(name)
    f = index_csv(name)
    if refresh or not f.exists():
        import yfinance as yf
        d = yf.download(INDEX_TICKERS[name], start="2004-01-01" if name.endswith("_long") or name == "india_vix"
                        else "2015-01-01",
                        auto_adjust=False, progress=False)
        close = d["Close"].squeeze().dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        f.parent.mkdir(parents=True, exist_ok=True)
        close.rename(name).to_csv(f, index_label="date")
        print(f"downloaded {INDEX_TICKERS[name]}: {len(close)} days -> {f}")
    return pd.read_csv(f, index_col="date", parse_dates=True)[name].sort_index()


# Official NSE size segments: Large = Nifty 100, Mid = Nifty Midcap 150, Small = Nifty Smallcap 250.
SEGMENT_LISTS = {"large": "ind_nifty100list.csv", "mid": "ind_niftymidcap150list.csv",
                 "small": "ind_niftysmallcap250list.csv"}
SEGMENT_URL = "https://nsearchives.nseindia.com/content/indices/"


def download_segments(dest=paths.SEGMENTS_CSV) -> pd.DataFrame:
    """Download today's Nifty 100 / Midcap 150 / Smallcap 250 lists into one CSV: symbol,segment,as_of.
    These are current lists: applying them to past dates has look-ahead bias (see README)."""
    import requests
    rows = []
    for seg, name in SEGMENT_LISTS.items():
        r = requests.get(SEGMENT_URL + name, headers=HDRS, timeout=30)
        r.raise_for_status()
        syms = pd.read_csv(io.StringIO(r.text))["Symbol"].astype(str).str.strip()
        rows += [(s, seg) for s in syms]
        print(f"{seg:5s}: {len(syms)} stocks ({name})")
    df = pd.DataFrame(rows, columns=["symbol", "segment"]).drop_duplicates("symbol")
    df["as_of"] = dt.date.today().isoformat()
    pathlib.Path(dest).parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["segment", "symbol"]).to_csv(dest, index=False)
    print(f"saved {dest} ({len(df)} stocks)")
    return df


def read_csv_dataset(path: str) -> pd.DataFrame:
    """Load the Nifty500 CSV dataset into standard columns (turnover = close x volume)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"ticker": "symbol"})
    df["symbol"] = df["symbol"].astype(str).str.strip().str.replace(r"\.NS$", "", regex=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["isin"] = None
    df["turnover"] = df["close"] * df["volume"]  # proxy: no value column in this dataset
    df = df.dropna(subset=["close"]).drop_duplicates(["date", "symbol"])
    return df[COLS].sort_values(["symbol", "date"]).reset_index(drop=True)


def detect_corp_actions(df: pd.DataFrame, tol: float = 0.04) -> pd.DataFrame:
    """Flag likely unadjusted splits/bonuses: a one-day close ratio near a standard ratio
    AND volume jumping by roughly the inverse ratio. REVIEW the output; a genuine crash
    with heavy volume can look the same. Returns symbol, ex_date, factor, ratio, vol_ratio."""
    g = df.sort_values(["symbol", "date"]).copy()
    g["ratio"] = g["close"] / g.groupby("symbol")["close"].shift()
    g["vol_ratio"] = g["volume"] / g.groupby("symbol")["volume"].shift().replace(0, np.nan)
    rows = []
    for _, r in g[g["ratio"] < 0.80].iterrows():
        for s in SPLIT_RATIOS:
            if abs(r["ratio"] - s) <= tol * s and r["vol_ratio"] >= 0.7 / s:
                rows.append((r["symbol"], r["date"], s, r["ratio"], r["vol_ratio"]))
                break
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "factor", "ratio", "vol_ratio"])


def drop_rows(df: pd.DataFrame, drop_csv: str | None) -> pd.DataFrame:
    """Remove known-bad rows listed in drop_csv (columns: symbol,start,end[,reason]; dates inclusive).
    For data-source glitches that are not corporate actions: stale frozen quotes, mispriced sessions."""
    if not drop_csv:
        return df
    bad = pd.read_csv(drop_csv, parse_dates=["start", "end"])
    mask = pd.Series(False, index=df.index)
    for r in bad.itertuples():
        mask |= (df["symbol"] == r.symbol) & (df["date"] >= r.start) & (df["date"] <= r.end)
    print(f"dropped {int(mask.sum())} bad rows listed in {drop_csv}")
    return df[~mask].reset_index(drop=True)


def build_db_from_csv(csv_path, db_path, auto_adjust=False, ca_csv=None,
                      detected_out=str(paths.DETECTED_ACTIONS), universe_csv=None, drop_csv=None):
    """Build the DuckDB ohlc table from the CSV dataset: drop listed bad rows, flag and apply splits."""
    df = drop_rows(read_csv_dataset(csv_path), drop_csv)
    if universe_csv:
        df = df[df["symbol"].isin(set(pd.read_csv(universe_csv)["symbol"]))]
    det = detect_corp_actions(df)
    det.to_csv(detected_out, index=False)
    use = ca_csv
    if auto_adjust and len(det):
        det[["symbol", "ex_date", "factor"]].to_csv(detected_out + ".apply.csv", index=False)
        use = detected_out + ".apply.csv"
    df = adjust(df, use)
    con = duckdb.connect(db_path)
    con.register("o", df)
    con.execute("create or replace table ohlc as select * from o")
    n = con.execute("select count(*), count(distinct symbol), min(date), max(date) from ohlc").fetchone()
    con.close()
    return n, len(det)
