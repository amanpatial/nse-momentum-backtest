"""Build the world equity index database from TradingView daily exports (no volume).

Usage: python world_import.py            (defaults from paths.py; downloads USD exchange rates from Yahoo once)
       python world_import.py --src "data/International Index data" --start 1995-01-01 --refresh-fx

Reads only the TradingView files listed in INDICES (named like "TVC_SPX, 1D.csv"; other files in the folder are
ignored), minus the near-duplicates in DUPLICATES (39 indices remain), and writes:
  * data/world_indices_prices.csv  Date,Ticker,Open,High,Low,Close  (one row per index per trading day)
  * data/world_indices.duckdb       ohlc table with the same columns as the stock databases, so every engine runs
                                    on it unchanged
  * data/world_indices_usd_prices.csv, data/world_indices_usd.duckdb   the same in US dollars: each OHLC value
                                    divided by that day's Yahoo rate (local currency per USD; fx.py cleans it).
                                    No USD price where the rate is missing (before the FX history starts, long gaps)
  * data/world_indices_list.csv     ticker, country, currency, source file, first / last date, cleaning notes

Cleaning (each logged in the list file):
  * weekend rows dropped (IG / CFD feeds quote on Sundays);
  * one-off bad prints dropped: a close more than 3x or below 1/3 of the median of the 11 closes around it
    (IBEX 1997/1999 x100 prints, S&P Sri Lanka 20 quoted at 2.00 in Aug 2012);
  * history before the last gap of more than 60 calendar days dropped (IG Nasdaq 1995/2000, IG OMX 1999, DJI 1914);
  * every index is put on one weekday calendar (the union of all trading days); a market holiday repeats the last
    close for up to 5 trading days (OHLC = that close, return 0), longer closures stay empty (no price: not bought,
    and sold at the next review, like a suspended stock).

No volume: `volume` / `adj_volume` are empty and `turnover` is a constant placeholder (Rs 1 lakh crore a day), so
the liquidity filter always passes. Do not use the volume-ratio filter on this database.
Local-currency prices in the first two files, US dollars in the USD files. Price indices (no dividends), except
the DAX (total return).
"""
from __future__ import annotations
import argparse
import pathlib

import duckdb
import numpy as np
import pandas as pd

import fx
import paths

# file stem -> (ticker shown in the dashboard and trade logs, country, currency)
INDICES = {
    "TVC_SPX": ("US S&P 500", "United States", "USD"),
    "TVC_DJI": ("US Dow Jones 30", "United States", "USD"),
    "IG_NASDAQ": ("US Nasdaq 100 (IG CFD)", "United States", "USD"),
    "TSX_DLY_TSX": ("Canada S&P/TSX", "Canada", "CAD"),
    "BMV_DLY_ME": ("Mexico S&P/BMV IPC", "Mexico", "MXN"),
    "BMFBOVESPA_DLY_IBOV": ("Brazil Ibovespa", "Brazil", "BRL"),
    "SP_DLY_IMV": ("Argentina S&P Merval", "Argentina", "ARS"),
    "BCS_DLY_MXIPSAGC": ("Chile IPSA", "Chile", "CLP"),
    "BVC_DLY_ICAP": ("Colombia COLCAP", "Colombia", "COP"),
    "TVC_UKX": ("UK FTSE 100", "United Kingdom", "GBP"),
    "XETR_DLY_DAX": ("Germany DAX (total return)", "Germany", "EUR"),
    "SPREADEX_CAC": ("France CAC 40 (Spreadex CFD)", "France", "EUR"),
    "TVC_AEX": ("Netherlands AEX", "Netherlands", "EUR"),
    "EURONEXT_DLY_BEL20": ("Belgium BEL 20", "Belgium", "EUR"),
    "EURONEXT_DLY_PSI20": ("Portugal PSI 20", "Portugal", "EUR"),
    "EURONEXT_DLY_BVLGR": ("Portugal PSI All-Share", "Portugal", "EUR"),
    "IG_IBEX": ("Spain IBEX 35 (IG CFD)", "Spain", "EUR"),
    "INDEX_FTSEMIB": ("Italy FTSE MIB", "Italy", "EUR"),
    "VIE_DLY_ATX": ("Austria ATX", "Austria", "EUR"),
    "ATHEX_DLY_GD": ("Greece Athens General", "Greece", "EUR"),
    "SIX_DLY_SMI": ("Switzerland SMI", "Switzerland", "CHF"),
    "IG_OMX": ("Sweden OMX 30 (IG CFD)", "Sweden", "SEK"),
    "OMXCOP_DLY_OMXC25": ("Denmark OMX C25", "Denmark", "DKK"),
    "INDEX_OBX": ("Norway OBX", "Norway", "NOK"),
    "GPW_DLY_WIG30": ("Poland WIG 30", "Poland", "PLN"),
    "BIST_DLY_XU030": ("Turkey BIST 30", "Turkey", "TRY"),
    "TVC_NI225": ("Japan Nikkei 225", "Japan", "JPY"),
    "TVC_HSI": ("Hong Kong Hang Seng", "Hong Kong", "HKD"),
    "INDEX_HSCEI": ("Hong Kong China Enterprises", "Hong Kong", "HKD"),
    "SSE_DLY_000016": ("China SSE 50", "China", "CNY"),
    "SSE_DLY_000300": ("China CSI 300", "China", "CNY"),
    "SZSE_399001": ("China Shenzhen Component", "China", "CNY"),
    "KRX_KOSPI50": ("Korea KOSPI 50", "South Korea", "KRW"),
    "INDEX_STI": ("Singapore Straits Times", "Singapore", "SGD"),
    "OANDA_SG30SGD": ("Singapore 30 (OANDA CFD)", "Singapore", "SGD"),
    "FTSEMYX_DLY_FBMKLCI": ("Malaysia KLCI", "Malaysia", "MYR"),
    "FTSEMYX_DLY_FBMT100": ("Malaysia Top 100", "Malaysia", "MYR"),
    "FTSEMYX_DLY_FBM70": ("Malaysia Mid 70", "Malaysia", "MYR"),
    "SET_DLY_SET50": ("Thailand SET 50", "Thailand", "THB"),
    "SET_DLY_MAI": ("Thailand MAI", "Thailand", "THB"),
    "IDX_DLY_LQ45": ("Indonesia LQ45", "Indonesia", "IDR"),
    "IDX_DLY_IDX80": ("Indonesia IDX 80", "Indonesia", "IDR"),
    "PSE_DLY_PSEI": ("Philippines PSEi", "Philippines", "PHP"),
    "HOSE_DLY_VN30": ("Vietnam VN30", "Vietnam", "VND"),
    "NSE_DLY_NIFTY": ("India Nifty 50", "India", "INR"),
    "NSE_DLY_CNX500": ("India Nifty 500", "India", "INR"),
    "PSX_DLY_KSE100": ("Pakistan KSE 100", "Pakistan", "PKR"),
    "SP_DLY_S&PSL20": ("Sri Lanka S&P SL20", "Sri Lanka", "LKR"),
}
# Near-duplicates left out of the databases (weekly USD return correlation 2005-2026 with the index kept, in brackets):
# each would let one country take two of the portfolio's slots. Their files stay in the folder; delete a line to add
# the index back. Hong Kong China Enterprises, US Nasdaq 100 and Thailand MAI are kept on purpose (different exposure).
DUPLICATES = {
    "Malaysia Top 100": "Malaysia KLCI (0.99)",
    "Malaysia Mid 70": "Malaysia KLCI (0.92 with Top 100)",
    "Indonesia IDX 80": "Indonesia LQ45 (0.99; IDX 80 starts 2019)",
    "India Nifty 500": "India Nifty 50 (0.99)",
    "Portugal PSI All-Share": "Portugal PSI 20 (0.97)",
    "US Dow Jones 30": "US S&P 500 (0.96)",
    "Singapore 30 (OANDA CFD)": "Singapore Straits Times (0.91; exchange data, not a CFD)",
    "China SSE 50": "China CSI 300 (0.95; covers Shanghai and Shenzhen)",
    "China Shenzhen Component": "China CSI 300 (0.94)",
}
TURNOVER_PLACEHOLDER = 1e12      # Rs 1 lakh crore a day: indices have no volume, the liquidity filter must pass
SPIKE = 3.0                      # bad print: close > 3x or < 1/3 of the centred 11-day median
MAX_GAP_DAYS = 60                # keep history only after the last gap longer than this (calendar days)
FILL_LIMIT = 5                   # trading days a holiday may repeat the last close


def read_one(path: pathlib.Path) -> tuple[pd.DataFrame, list]:
    """One TradingView file -> date-indexed open/high/low/close, cleaned; plus a list of cleaning notes."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["time"].astype(str).str[:10])
    df = df.dropna(subset=["close"])
    df = df[(df["close"] > 0) & (df["date"].dt.dayofweek < 5)]
    df = df.drop_duplicates("date", keep="last").set_index("date").sort_index()[["open", "high", "low", "close"]]
    notes = []
    med = df["close"].rolling(11, center=True, min_periods=3).median()
    bad = (df["close"] > SPIKE * med) | (df["close"] < med / SPIKE)
    if bad.any():
        notes.append(f"dropped {int(bad.sum())} bad prints ({', '.join(str(d.date()) for d in df.index[bad])})")
        df = df[~bad]
    gaps = df.index.to_series().diff().dt.days
    long_gaps = gaps[gaps > MAX_GAP_DAYS]
    if len(long_gaps):
        cut = long_gaps.index[-1]
        notes.append(f"history before {cut.date()} dropped ({int(long_gaps.iloc[-1])}-day gap)")
        df = df.loc[cut:]
    # open/high/low missing or outside the close (some early series are close-only): use the close
    for c in ("open", "high", "low"):
        df[c] = df[c].where(df[c] > 0, df["close"])
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df, notes


def write(o: pd.DataFrame, prices_out: pathlib.Path, db_out: pathlib.Path):
    """Long table date, symbol, open, high, low, close -> price CSV + DuckDB ohlc table (stock-database columns)."""
    o = o.dropna(subset=["close"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    pd.DataFrame({"Date": o["date"].dt.date, "Ticker": o["symbol"], "Open": o["open"], "High": o["high"],
                  "Low": o["low"], "Close": o["close"]}).to_csv(prices_out, index=False)
    o["isin"] = None
    o["volume"] = np.nan
    o["turnover"] = TURNOVER_PLACEHOLDER
    o["adj_factor"] = 1.0
    for c in ("open", "high", "low", "close"):
        o[f"adj_{c}"] = o[c]
    o["adj_volume"] = np.nan
    o = o[["date", "symbol", "isin", "open", "high", "low", "close", "volume", "turnover",
           "adj_factor", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]]
    con = duckdb.connect(str(db_out))
    con.register("o", o)
    con.execute("create or replace table ohlc as select * from o")
    con.close()
    return o


def to_usd(o: pd.DataFrame, ccy: dict, cal: pd.DatetimeIndex, refresh_fx: bool) -> tuple[pd.DataFrame, dict]:
    """Divide every OHLC value by that day's rate (local currency per USD); rows with no rate get no USD price."""
    rate, notes = fx.rates(list(set(ccy.values())), cal, refresh_fx)
    rate["USD"] = 1.0
    r = rate.stack().rename("rate").rename_axis(["date", "currency"]).reset_index()
    u = o.assign(currency=o["symbol"].map(ccy)).merge(r, on=["date", "currency"], how="left")
    for c in ("open", "high", "low", "close"):
        u[c] = u[c] / u["rate"]
    return u[["date", "symbol", "open", "high", "low", "close"]], notes


def build(src: pathlib.Path, start: str, prices_out: pathlib.Path, db_out: pathlib.Path, list_out: pathlib.Path,
          usd_prices_out: pathlib.Path | None = None, usd_db_out: pathlib.Path | None = None, refresh_fx=False):
    """Read every file in INDICES from src, align to one calendar, write the price CSV, the database and the list;
    with usd_prices_out / usd_db_out also the US-dollar versions."""
    frames, rows = {}, []
    for stem, (ticker, country, ccy) in INDICES.items():
        if ticker in DUPLICATES:
            continue
        f = src / f"{stem}, 1D.csv"
        if not f.exists():
            print(f"missing: {f.name} (skipped)")
            continue
        df, notes = read_one(f)
        df = df.loc[start:]
        frames[ticker] = df
        rows.append(dict(ticker=ticker, country=country, currency=ccy, file=f.name, first=df.index[0].date(),
                         last=df.index[-1].date(), days=len(df), notes="; ".join(notes)))
    cal = pd.DatetimeIndex(sorted(set().union(*[d.index for d in frames.values()])))
    long = []
    for ticker, df in frames.items():
        span = cal[(cal >= df.index[0]) & (cal <= df.index[-1])]
        d = df.reindex(span)
        close = d["close"].ffill(limit=FILL_LIMIT)
        filled = d["close"].isna() & close.notna()
        for c in ("open", "high", "low"):
            d[c] = d[c].where(~filled, close)
        d["close"] = close
        d = d.dropna(subset=["close"]).rename_axis("date").reset_index()
        d["symbol"] = ticker
        long.append(d)
    o = write(pd.concat(long, ignore_index=True), prices_out, db_out)
    lst = pd.DataFrame(rows)
    if usd_prices_out and usd_db_out:
        ccy = {r["ticker"]: r["currency"] for r in rows}
        u, fx_notes = to_usd(o[["date", "symbol", "open", "high", "low", "close"]], ccy, cal, refresh_fx)
        u = write(u, usd_prices_out, usd_db_out)
        first = u.groupby("symbol")["date"].min().dt.date
        lst["usd_first"] = lst["ticker"].map(first)
        lst["fx_notes"] = lst["currency"].map(fx_notes).fillna("USD index: no conversion")
        print(f"US dollar version: {u['symbol'].nunique()} indices, {len(u)} rows -> {usd_db_out}, {usd_prices_out}")
    lst = lst.sort_values("first")
    lst.to_csv(list_out, index=False)
    for r in lst[lst["notes"] != ""].itertuples():
        print(f"  {r.ticker}: {r.notes}")
    print(f"{len(frames)} indices, {len(o)} rows, {o['date'].min().date()} to {o['date'].max().date()} -> "
          f"{db_out}, {prices_out}, {list_out}")


def main():
    """CLI wrapper around build()."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(paths.WORLD_SRC), help="folder with the TradingView index exports")
    ap.add_argument("--start", default="1990-01-01", help="drop rows before this date")
    ap.add_argument("--prices-out", default=str(paths.PRICES_WORLD))
    ap.add_argument("--db", default=str(paths.DB_WORLD))
    ap.add_argument("--list-out", default=str(paths.WORLD_LIST))
    ap.add_argument("--usd-prices-out", default=str(paths.PRICES_WORLD_USD))
    ap.add_argument("--usd-db", default=str(paths.DB_WORLD_USD))
    ap.add_argument("--refresh-fx", action="store_true", help="download the Yahoo exchange rates again")
    a = ap.parse_args()
    build(pathlib.Path(a.src), a.start, pathlib.Path(a.prices_out), pathlib.Path(a.db), pathlib.Path(a.list_out),
          pathlib.Path(a.usd_prices_out), pathlib.Path(a.usd_db), a.refresh_fx)


if __name__ == "__main__":
    main()
