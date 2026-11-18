"""
Unit tests: ATR and indicator snapshot are taken from the SIGNAL candle.

Covered change:
  _open_position(direction, row, side_spec, signal_row=None)
  _simulate() stores the signal candle in pending_entry["signal_row"].

  At the open of the entry candle its own high/low/close (and therefore its
  ATR) do not exist yet. The live trader sizes stops from the last CLOSED
  candle, so the backtest must do the same.

Run:  pytest tests/test_signal_candle_context.py -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_engine import BacktestEngine
from trading.position_manager import PositionManager

TS0 = pd.Timestamp("2026-11-18 11:45", tz="UTC")
TS1 = pd.Timestamp("2026-11-18 12:00", tz="UTC")   # SIGNAL candle
TS2 = pd.Timestamp("2026-11-18 12:15", tz="UTC")   # ENTRY candle
TS3 = pd.Timestamp("2026-11-18 12:30", tz="UTC")

SIDES = ("long", "short")


class FakeExecutor:
    """No tickSize -> no rounding, levels stay exactly as computed."""

    def get_instrument_info(self, symbol):
        return False, "instrument info unavailable"


def make_side_spec():
    return {
        "stop_loss_atr_mult": 3.0,
        "take_profit_atr_mult": 6.0,
        "stop_loss_pct": 2.0,
        "take_profit_pct": [4.0],
        "management": {},
    }


def signal_candle():
    """ATR 1.0, rsi 60, close 99 — this is what is known at entry time."""
    return {
        "timestamp": TS1, "open": 98.0, "high": 100.5, "low": 97.5,
        "close": 99.0, "volume": 1000.0, "atr_14": 1.0, "rsi_14": 60.0,
    }


def entry_candle(fill=100.0):
    """ATR inflated to 5.0 by its own range — NOT known at the entry moment."""
    return {
        "timestamp": TS2, "open": 100.0, "high": 102.5, "low": 99.5,
        "close": fill, "volume": 5000.0, "atr_14": 5.0, "rsi_14": 70.0,
    }


# ---------------------------------------------------------------------------
# 1. _open_position
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,expected", [
    ("long", (97.0, 106.0)),    # 3 x 1.0 and 6 x 1.0, not 3 x 5.0 / 6 x 5.0
    ("short", (103.0, 94.0)),
])
def test_atr_taken_from_signal_candle(direction, expected):
    pos = BacktestEngine._open_position(
        direction, entry_candle(), make_side_spec(), signal_row=signal_candle()
    )
    assert (pos["stop_loss"], pos["take_profit"]) == pytest.approx(expected)


def test_snapshot_comes_from_signal_candle():
    pos = BacktestEngine._open_position(
        "long", entry_candle(), make_side_spec(), signal_row=signal_candle()
    )
    snap = pos["entry_snapshot"]
    assert snap["atr_14"] == 1.0
    assert snap["rsi_14"] == 60.0
    assert snap["volume"] == 1000.0
    assert snap["close"] == 99.0        # signal close, NOT the fill price


def test_entry_price_and_time_come_from_entry_candle():
    pos = BacktestEngine._open_position(
        "long", entry_candle(fill=100.5), make_side_spec(),
        signal_row=signal_candle(),
    )
    assert pos["entry_price"] == 100.5
    assert pos["entry_time"] == TS2


def test_without_signal_row_old_behaviour_is_kept():
    pos = BacktestEngine._open_position("long", entry_candle(), make_side_spec())
    assert (pos["stop_loss"], pos["take_profit"]) == pytest.approx((85.0, 130.0))
    assert pos["entry_snapshot"]["atr_14"] == 5.0


def test_nan_signal_atr_falls_back_to_percent():
    sig = signal_candle()
    sig["atr_14"] = float("nan")
    pos = BacktestEngine._open_position(
        "long", entry_candle(), make_side_spec(), signal_row=sig
    )
    # 2% / 4% of 100 — the entry candle ATR (5.0) must NOT be used.
    assert (pos["stop_loss"], pos["take_profit"]) == pytest.approx((98.0, 104.0))


# ---------------------------------------------------------------------------
# 2. _simulate: the whole pending_entry plumbing
# ---------------------------------------------------------------------------

def make_spec():
    return {
        "long": {
            "entry": [{"type": "compare", "left": "rsi_14", "op": ">", "right": 50}],
            **make_side_spec(),
        },
        "filters": [],
    }


def make_df(last_low=99.5, last_close=103.0):
    return pd.DataFrame([
        {"timestamp": TS0, "open": 99.0, "high": 100.0, "low": 98.0,
         "close": 99.0, "volume": 900.0, "atr_14": 1.0, "rsi_14": 40.0},
        signal_candle(),                     # signal fires here
        entry_candle(fill=102.0),            # entry at open = 100.0
        {"timestamp": TS3, "open": 102.0, "high": 103.5, "low": last_low,
         "close": last_close, "volume": 5000.0, "atr_14": 5.0, "rsi_14": 70.0},
    ])


def run_sim(df):
    engine = BacktestEngine(fetcher=None)
    trades, _, _ = engine._simulate(df, make_spec(), 1000.0, 0.055, 0.0)
    return trades


def test_simulate_uses_signal_candle_for_snapshot():
    trades = run_sim(make_df())
    assert len(trades) == 1
    trade = trades[0]
    assert trade["entry_price"] == 100.0          # open of the ENTRY candle
    assert trade["entry_time"] == TS2
    assert trade["entry_snapshot"]["atr_14"] == 1.0
    assert trade["entry_snapshot"]["rsi_14"] == 60.0
    assert trade["entry_snapshot"]["close"] == 99.0
    assert trade["exit_reason"] == "end_of_period"


def test_stop_is_sized_from_signal_candle_atr():
    # Dip to 90: with the signal ATR the stop is 97 and IS hit.
    # With the entry-candle ATR the stop would be 85 and would NOT be hit.
    trades = run_sim(make_df(last_low=90.0, last_close=91.0))
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "stop_loss"
    assert trades[0]["exit_price"] == pytest.approx(97.0)


# ---------------------------------------------------------------------------
# 3. Parity with the live position manager
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", SIDES)
def test_levels_match_live_position_manager(direction):
    sig = signal_candle()
    fill = 100.0
    spec = make_side_spec()

    pos = BacktestEngine._open_position(
        direction, entry_candle(fill=fill), spec, signal_row=sig
    )
    pm = PositionManager(FakeExecutor(), "TESTUSDT")
    stop, take = pm._compute_tp_sl(direction, fill, spec, sig)

    assert (stop, take) == pytest.approx((pos["stop_loss"], pos["take_profit"]))