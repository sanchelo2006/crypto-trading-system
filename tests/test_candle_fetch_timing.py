"""
Unit tests for candle-boundary driven data fetching in the live trader.

Covered change:
  DATA_FETCH_MIN_INTERVAL_SEC (240 sec wall-clock timer) is replaced by
  CANDLE_FETCH_DELAY_SEC / CANDLE_INTERVAL_MINUTES and the helpers
  _ts_seconds(), _candle_boundary(), _needs_fresh_candles().

  Goal: the last CLOSED candle is seen a few seconds after it closes, so the
  live entry happens at the open of the next candle - exactly like the backtest.

Run:  pytest tests/test_candle_fetch_timing.py -q
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import trading.auto_trader as auto_trader
from trading.auto_trader import AutoTraderSymbol


def utc(hour, minute, second=0, microsecond=0):
    """Fixed test date, UTC."""
    return datetime(2026, 11, 18, hour, minute, second, microsecond,
                    tzinfo=timezone.utc)


def boundary_of(now):
    """Independent reference implementation of the 15m floor."""
    return now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)


def closed_candle_of(now):
    """Open time of the last CLOSED candle at moment `now`."""
    return boundary_of(now) - timedelta(minutes=15)


def make_trader(cached_candle_time=None):
    """
    AutoTraderSymbol WITHOUT __init__ (the real one opens files and calls the
    exchange). _needs_fresh_candles only reads _cached_candle_time.
    """
    trader = AutoTraderSymbol.__new__(AutoTraderSymbol)
    trader._cached_candle_time = cached_candle_time
    return trader


# ---------------------------------------------------------------------------
# 1. Candle boundary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("now,expected", [
    (utc(12, 7, 33, 123456), utc(12, 0)),
    (utc(12, 15, 0), utc(12, 15)),
    (utc(12, 59, 59), utc(12, 45)),
    (utc(0, 0, 5), utc(0, 0)),
    (utc(23, 59, 59), utc(23, 45)),
])
def test_candle_boundary_floors_to_quarter(now, expected):
    assert AutoTraderSymbol._candle_boundary(now) == expected


# ---------------------------------------------------------------------------
# 2. Timestamp normalization
# ---------------------------------------------------------------------------

def test_ts_seconds_accepts_all_timestamp_forms():
    dt = utc(12, 0)
    forms = [dt, dt.replace(tzinfo=None), dt.isoformat(), pd.Timestamp(dt)]
    values = [AutoTraderSymbol._ts_seconds(v) for v in forms]
    assert all(v == values[0] for v in values)
    assert values[0] == dt.timestamp()


@pytest.mark.parametrize("value", [None, "not a timestamp", 42])
def test_ts_seconds_returns_none_for_unusable_values(value):
    assert AutoTraderSymbol._ts_seconds(value) is None


# ---------------------------------------------------------------------------
# 3. Fetch decision
# ---------------------------------------------------------------------------

def test_first_fetch_when_cache_is_empty():
    trader = make_trader(None)
    assert trader._needs_fresh_candles(utc(12, 0, 30)) is True


def test_no_fetch_when_cache_holds_last_closed_candle():
    trader = make_trader(utc(12, 0))          # 12:00 candle closed at 12:15
    assert trader._needs_fresh_candles(utc(12, 20, 0)) is False


def test_new_candle_is_fetched_right_after_boundary():
    # 12:15:06: the 12:00 candle just closed. The old 240-sec timer could
    # keep the trader blind for up to 4 minutes here.
    trader = make_trader(utc(11, 45))
    assert trader._needs_fresh_candles(utc(12, 15, 6)) is True


def test_publication_delay_blocks_fetch():
    trader = make_trader(utc(11, 45))
    assert trader._needs_fresh_candles(utc(12, 15, 2)) is False   # < 5 sec
    assert trader._needs_fresh_candles(utc(12, 15, 5)) is True    # == delay


def test_stale_cache_is_retried_until_exchange_publishes():
    # Exchange returned an older candle: the cache stays behind, so the next
    # iteration (15 sec later) tries again instead of waiting 15 minutes.
    trader = make_trader(utc(11, 30))
    assert trader._needs_fresh_candles(utc(12, 15, 20)) is True
    assert trader._needs_fresh_candles(utc(12, 15, 35)) is True


@pytest.mark.parametrize("cached", [
    utc(12, 0),                     # datetime, tz-aware
    utc(12, 0).replace(tzinfo=None),  # naive datetime -> assumed UTC
    utc(12, 0).isoformat(),         # ISO string (restored state)
    pd.Timestamp(utc(12, 0)),       # what df.to_dict("records") gives
])
def test_cached_candle_type_does_not_cause_extra_fetch(cached):
    trader = make_trader(cached)
    assert trader._needs_fresh_candles(utc(12, 20)) is False


def test_wall_clock_throttle_constant_is_gone():
    assert not hasattr(auto_trader, "DATA_FETCH_MIN_INTERVAL_SEC")


# ---------------------------------------------------------------------------
# 4. A full hour of the real 15-second loop
# ---------------------------------------------------------------------------

def test_one_fetch_per_candle_over_an_hour():
    trader = make_trader(None)
    start = utc(12, 0, 0)
    fetches = []

    for step in range(240):                     # 60 min / 15 sec
        now = start + timedelta(seconds=15 * step)
        if trader._needs_fresh_candles(now):
            fetches.append(now)
            # simulate a successful download of the last closed candle
            trader._cached_candle_time = closed_candle_of(now)

    assert len(fetches) == 4                    # old 240-sec timer: 15 per hour
    for t in fetches:
        lag = (t - boundary_of(t)).total_seconds()
        assert 0 <= lag <= 20                   # seen within 20 sec of the close