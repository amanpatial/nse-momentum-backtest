# Volatility: exact formulas used in this backtest

The volatility filter removes the most volatile stocks **before** ranking by momentum. At every review date:

1. Take the eligible stocks: priced that day, with a momentum (ROC) value, and liquid
   (average daily traded value over the last 20 trading days ≥ ₹0.5 crore).
2. Compute each one's volatility (formula below).
3. Find the cut-off = the **90th percentile** of those volatilities (for "drop the most volatile 10%").
4. Remove every stock above the cut-off. Rank the rest by ROC; the momentum rules then apply.
   A stock already held that goes above the cut-off is sold at that review (exit reason
   `ineligible: too volatile` in the trade file).

## 1. Backtest measure (default): standard deviation of daily returns, annualised

For stock *s* on review date *d*, with *C(t)* = daily **close** (TradingView split-adjusted):

| Step | Formula | Notes |
|---|---|---|
| Closes | the last **64** closes up to and including *d* | 64 closes give 63 daily returns. Window = **63 trading days** (market days only). |
| Daily return | r(t) = C(t) / C(t−1) − 1 | close to close, so overnight gaps are included |
| Mean | r̄ = (1/63) × Σ r(t) | |
| Variance | σ² = Σ (r(t) − r̄)² / (63 − 1) | sample variance (divides by n − 1) |
| Daily std | σ = √σ² | |
| **Annualised volatility** | **σ_annual = σ × √252** | 252 trading days a year; reported as % a year |

Data rules: if a stock has no bar on a day, its last close is carried forward for up to 5 days (longer gaps =
no price). At least 50 of the 63 returns must exist, otherwise the stock has no volatility value.
Code: `backtest.volatility()` (vol_freq `daily`, vol_window 63); the cut-off is in `backtest.ranked_eligible()`
(`quantile(0.9)`, linear interpolation).

Spreadsheet version (closes in B2:B65, oldest first):
`=STDEV.S(B3:B65/B2:B64-1)*SQRT(252)` (array formula), or put the daily returns in C3:C65 and use
`=STDEV.S(C3:C65)*SQRT(252)`.

## 2. TradingView screener "Volatility 1M" (for comparison)

From TradingView's help article "How is Volatility calculated in the Screener?":

| Step | Formula | Notes |
|---|---|---|
| Bars | every daily bar in the last **30 calendar days** up to *d* | ≈ 21 trading days |
| Daily range | g(t) = (High(t) − Low(t)) / Low(t) × 100 | intraday range only, overnight gaps ignored |
| **Volatility 1M** | **average of g(t)** over those bars | % a day, not annualised |

Code: `backtest.tv_volatility()` (vol_freq `tv_month`).
**Conversion:** backtest annualised std ≈ 10 × TradingView Volatility 1M (random-walk theory √252 / 1.596 = 9.95;
median 10.1 on this data, but it varies by stock: middle half 8.8× to 11.7×).

## 3. Worked example: IMFA on 2025-11-20

In the trade file of the recommended combination (`trades_12M_45d_nostop_vol_mkt.csv`), IMFA was sold on
2025-11-20 with exit reason `ineligible: too volatile (53.2% a year > cut-off 40.0% a year, most volatile 10%)`.
Every input number is in [`docs/volatility_example_IMFA_2025-11-20.csv`](volatility_example_IMFA_2025-11-20.csv) (64 closes, daily returns, deviations, and the highs/lows
of the 30-day TradingView window), so you can check it against the TradingView chart of `NSE:IMFA` (daily).

**Backtest measure**
- Closes: 2025-08-19 to 2025-11-20 (64 closes); first return on 2025-08-20:
  832.95 / 826.95 − 1 = 0.7256%
- Mean daily return r̄ = 0.7991%
- Variance σ² = Σ(r − r̄)² / 62 = 0.0011251509
- Daily std σ = √σ² = 3.3543%
- **Annualised = 3.3543% × √252 = 53.25% a year**
- Cut-off that day = 90th percentile of 226 eligible stocks = **39.95% a year**
- 53.2% > 40.0% → IMFA was the 9th most volatile stock → **dropped (sold)**

**TradingView Volatility 1M, same stock and date**
- 20 daily bars from 2025-10-23 to 2025-11-20; last bar: (1363.80 − 1305.10) / 1305.10 × 100 = 4.50%
- **Average of the 20 ranges = 5.93% a day** (≈ 59% a year using the ×10 conversion)
- TradingView-measure cut-off that day: 3.86% a day; IMFA was 3rd highest → it would also be
  dropped by the TradingView measure on this date.

## 4. How to check the trade file on TradingView

Trade file: `results/nifty250tv/grid/trades_detail/trades_12M_45d_nostop_vol_mkt.csv` (from `python trade_report.py`).

- Open `tradingview_symbol` (e.g. `NSE:IMFA`) on the **daily** chart, with dividend adjustment **off**
  (TradingView's default; splits/bonuses are adjusted).
- `entry_price_close` = the close on `entry_date`; `exit_price` = the close on `exit_price_from_date`
  (= `exit_date`, except 9 trades where the stock had no bar that day and the previous close is used).
  Stop-loss exits (none in this combination) fill at the stop level or the open on a gap.
- `net_return_%_after_costs` = exit × (1 − 0.12%) / (entry × (1 + 0.12%)) − 1; `profit_rs` uses `shares` and `invested_rs`.
- Open positions (`status = OPEN`) are valued at the last close, without selling costs.
- All 2,415 entry/exit prices were checked against the raw TradingView export files: every one matches the close
  of the dated bar (to ₹0.01).
