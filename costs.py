"""Zerodha delivery (CNC) charges per trade, to justify the backtest's --cost-bps.

Usage: python costs.py --order 500000 --slippage-bps 9

Rates from zerodha.com/charges (equity delivery), updated 2026-12-17 with the BSE transaction charge (0.00375%).
Update RATES if they change. The dashboard's cost option uses per_side_bps(); the DP charge is left out there
(a flat Rs 15.34 per stock per sell day, about 0.3 bps on a Rs 5 lakh order).
STT is charged on both buy and sell for delivery trades on every broker, so it can't be avoided.
"""
import argparse

RATES = {
    "brokerage": 0.0,            # Rs 0 for delivery
    "stt": 0.001,                # 0.1% on buy and sell
    "stamp_buy": 0.00015,        # 0.015% on buy only
    "txn": 0.0000375,            # exchange transaction charge, both sides: BSE 0.00375% (NSE 0.00307%)
    "sebi": 10 / 1e7,            # Rs 10 per crore, both sides
    "gst": 0.18,                 # on brokerage + transaction charge + SEBI fee
    "dp_per_sell": 15.34,        # Rs per stock per sell day (flat)
}


def charges(value: float, side: str) -> dict:
    """Zerodha delivery charges in Rs for one buy or sell order of the given value."""
    r = RATES
    c = {"brokerage": value * r["brokerage"], "stt": value * r["stt"],
         "stamp": value * r["stamp_buy"] if side == "buy" else 0.0,
         "txn": value * r["txn"], "sebi": value * r["sebi"]}
    c["gst"] = r["gst"] * (c["brokerage"] + c["txn"] + c["sebi"])
    c["dp"] = r["dp_per_sell"] if side == "sell" else 0.0
    c["total"] = sum(c.values())
    return c


def per_side_bps() -> tuple[float, float, float]:
    """(buy, sell, average) charges in bps of the order value, without the flat DP charge. The backtest charges the
    same cost on every buy and sell, so the average per side gives the same round-trip cost."""
    r = RATES
    both = r["brokerage"] + r["stt"] + r["txn"] + r["sebi"] + r["gst"] * (r["brokerage"] + r["txn"] + r["sebi"])
    buy, sell = (both + r["stamp_buy"]) * 1e4, both * 1e4
    return buy, sell, (buy + sell) / 2


ZERODHA_BPS = round(per_side_bps()[2], 1)   # cost per side used by the dashboard


def main():
    """CLI: print the per-side charge breakdown and the matching --cost-bps value."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=float, default=500000, help="order value in Rs (default: 5%% of Rs 1 cr)")
    ap.add_argument("--slippage-bps", type=float, default=9, help="assumed slippage per side vs the close")
    a = ap.parse_args()

    b, s = charges(a.order, "buy"), charges(a.order, "sell")
    print(f"Order value Rs {a.order:,.0f}\n")
    print(f"{'charge':<10}{'buy Rs':>10}{'sell Rs':>10}")
    for k in b:
        print(f"{k:<10}{b[k]:>10.2f}{s[k]:>10.2f}")
    per_side = (b["total"] + s["total"]) / 2 / a.order * 1e4
    print(f"\nbuy {b['total'] / a.order:.3%}  sell {s['total'] / a.order:.3%}  "
          f"round trip {(b['total'] + s['total']) / a.order:.3%}")
    print(f"statutory + broker cost per side: {per_side:.1f} bps")
    print(f"with {a.slippage_bps:g} bps slippage: --cost-bps {per_side + a.slippage_bps:.0f}")


if __name__ == "__main__":
    main()
