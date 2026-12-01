"""Tests the strategy-vs-index alignment and streak logic in index_compare.py (offline, synthetic data).

Run: python -m pytest tests/   or   python tests/test_index_compare.py
"""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # import the repo-root modules
from index_compare import align, streaks  # noqa: E402


def test_missing_index_day_is_folded_not_dropped():
    """A strategy day absent from the index series is compounded into the next index day; total return kept."""
    days = pd.bdate_range("2024-01-01", periods=5)
    strat = pd.Series([0.01, 0.09, -0.02, 0.03, 0.00], index=days)      # +9% on day 2
    index_close = pd.Series([100.0, 103.0, 102.0, 101.0], index=days.delete(1)).rename("nifty500")
    # index close before the period, so the first day has an index return too
    index_close = pd.concat([pd.Series([99.0], index=[days[0] - pd.Timedelta(days=3)]), index_close])
    df = align(strat, index_close)
    assert list(df.index) == list(days.delete(1))                     # index trading days only
    assert abs(df.strategy.iloc[1] - (1.09 * 0.98 - 1)) < 1e-12         # day 2 folded into day 3
    assert abs((1 + df.strategy).prod() - (1 + strat).prod()) < 1e-12   # total return unchanged
    assert abs(df.nifty500.iloc[1] - (103.0 / 100.0 - 1)) < 1e-12


def test_streaks_find_longest_run():
    """Longest run of True, with its first and last date."""
    days = pd.bdate_range("2024-01-01", periods=8)
    n, start, end = streaks(pd.Series([True, False, True, True, True, False, True, True], index=days))
    assert (n, start, end) == (3, days[2], days[4])


if __name__ == "__main__":
    test_missing_index_day_is_folded_not_dropped()
    test_streaks_find_longest_run()
    print("INDEX COMPARE OK")
